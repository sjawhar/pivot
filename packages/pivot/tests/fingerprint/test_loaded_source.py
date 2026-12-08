"""`loaded_source`: the source each user module was compiled from, as fingerprinting reads it."""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import io
import linecache
import logging
import marshal
import multiprocessing.process
import os
import pathlib
import py_compile
import shutil
import socket
import subprocess
import sys
import threading
import time
import tomllib
import types
import uuid
import zipfile
import zipimport
from collections.abc import Callable, Mapping, Sequence
from importlib import _bootstrap_external
from typing import TYPE_CHECKING, Any, cast, final, override

import pytest
import xxhash
from packaging import specifiers, version
from tests import helpers, installed_dists

from pivot import discovery, exceptions, loaded_source, loaders
from pivot.cli import _run_common
from pivot.executor import core as executor_core
from pivot.executor import worker

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from pytest_mock import MockerFixture


@pytest.fixture(autouse=True)
def _isolated_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts from an empty record, as a new process does."""
    monkeypatch.setattr(loaded_source, "_by_file", {})
    monkeypatch.setattr(loaded_source, "_by_module", {})
    monkeypatch.setattr(loaded_source, "_recorded_objects", {})
    monkeypatch.setattr(loaded_source, "_line_entries", {})
    monkeypatch.setattr(loaded_source, "_token", None)
    monkeypatch.setattr(loaded_source, "_coordinator", None)
    monkeypatch.setattr(loaded_source, "_sent_token", None)
    monkeypatch.setattr(loaded_source, "_unseen", set[str]())
    monkeypatch.setattr(loaded_source, "_warned", set[str]())


def _load(path: pathlib.Path, text: str, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Write `text` to `path`, compile and run it as a module, and record it as loaded."""
    data = text.encode()
    path.write_bytes(data)
    name = f"loaded_{uuid.uuid4().hex}"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    monkeypatch.setitem(sys.modules, name, module)
    exec(compile(data, str(path), "exec"), vars(module))
    loaded_source.record(str(path), name, data)
    return module


def _import_with(name: str, loader: importlib.abc.Loader, path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_loader(name, loader, origin=path)
    assert spec is not None and spec.loader is not None
    spec.has_location = True
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _text(path: pathlib.Path, data: bytes) -> str:
    return f"{path.resolve()}\0{xxhash.xxh64(data).hexdigest()}"


def test_getsource_reads_the_loaded_text_after_the_file_is_edited(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`inspect.getsource` re-reads an edited file; `loaded_source.getsource` returns the text
    the function was compiled from."""
    path = tmp_path / "helper.py"
    module = _load(path, 'def value():\n    return "alpha"\n', monkeypatch)
    path.write_text('def value():\n    return "bravo, edited after the load"\n')

    assert "bravo" in inspect.getsource(module.value), "inspect reads the edited file"
    assert loaded_source.getsource(module.value) == 'def value():\n    return "alpha"\n'
    assert "alpha" in inspect.getsource(module.value), "the loaded text stays in linecache"


def test_getsource_follows_a_functools_cache_wrapper_to_its_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `functools.cache` helper has no code object of its own; its source is the wrapped
    function's, read from the loaded text as for any function."""
    path = tmp_path / "cached.py"
    loaded = "import functools\n\n\n@functools.cache\ndef table(n):\n    return tuple(range(n))\n"
    module = _load(path, loaded, monkeypatch)
    path.write_text(loaded.replace("range(n)", "range(n + 1000)"))

    assert loaded_source.getsource(module.table) == (
        "@functools.cache\ndef table(n):\n    return tuple(range(n))\n"
    )


def test_getsource_restores_the_loaded_text_after_linecache_is_cleared(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "helper.py"
    module = _load(path, "class Settings:\n    SCALE = 2\n", monkeypatch)
    path.write_text("class Settings:\n    SCALE = 3000\n")
    assert loaded_source.getsource(module.Settings) == "class Settings:\n    SCALE = 2\n"

    linecache.clearcache()

    assert loaded_source.getsource(module.Settings) == "class Settings:\n    SCALE = 2\n"


def test_a_file_loaded_again_replaces_its_text(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "helper.py"
    first = _load(path, 'def value():\n    return "alpha"\n', monkeypatch)
    assert loaded_source.getsource(first.value) == 'def value():\n    return "alpha"\n'
    token = loaded_source.token()

    again = _load(path, 'def value():\n    return "bravo"\n', monkeypatch)

    assert loaded_source.getsource(again.value) == 'def value():\n    return "bravo"\n'
    assert loaded_source.digest(str(path)) == (
        xxhash.xxh64(b'def value():\n    return "bravo"\n').hexdigest()
    )
    assert loaded_source.token() != token, "the token follows the record"


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"def f():\r\n    return 1\r\n", id="crlf"),
        pytest.param(b"def f():\n    return 1", id="no-final-newline"),
        pytest.param(b"", id="empty"),
        pytest.param(b"\xef\xbb\xbfdef f():\n    return '\xc3\xa9'\n", id="utf-8-bom"),
        pytest.param(b"# -*- coding: latin-1 -*-\nX = '\xe9'\n", id="latin-1-cookie"),
    ],
)
def test_loaded_lines_are_the_lines_linecache_reads_from_the_file(
    tmp_path: pathlib.Path, data: bytes
) -> None:
    """The text fingerprinting hashes for an unedited file is the text `inspect` reads from it,
    so recorded fingerprints do not change."""
    path = tmp_path / "source.py"
    path.write_bytes(data)

    assert loaded_source._source_lines(data) == linecache.updatecache(str(path))


def test_digest_answers_by_module_file_and_by_resolved_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)

    module = _load(link / "mod.py", "VALUE = 1\n", monkeypatch)

    expected = xxhash.xxh64(b"VALUE = 1\n").hexdigest()
    resolved = (real / "mod.py").resolve()
    assert loaded_source.digest(str(link / "mod.py")) == expected
    assert loaded_source.digest(str(resolved)) == expected
    assert loaded_source.digests()[module.__name__] == _text(resolved, b"VALUE = 1\n")
    assert loaded_source.digest(str(tmp_path / "never_loaded.py")) is None


def test_prune_forgets_modules_no_longer_loaded_and_their_linecache_lines(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An import session's end removes its modules; their entries and the `linecache` lines
    pinned for them go too, so `inspect` reads such a file from disk again."""
    kept = _load(tmp_path / "kept.py", "VALUE = 1\n", monkeypatch)
    gone = _load(tmp_path / "gone.py", "def value():\n    return 2\n", monkeypatch)
    loaded_source.getsource(gone.value)
    assert str(tmp_path / "gone.py") in linecache.cache, "getsource pinned the loaded lines"
    token = loaded_source.token()
    monkeypatch.delitem(sys.modules, gone.__name__)

    loaded_source.prune()

    assert loaded_source.digest(str(tmp_path / "gone.py")) is None
    assert str(tmp_path / "gone.py") not in linecache.cache
    assert loaded_source.digest(str(tmp_path / "kept.py")) is not None
    assert kept.__name__ in loaded_source.digests()
    assert loaded_source.token() != token


def test_a_module_from_another_loader_is_recorded_from_that_loader(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record is about the module, not the loader: a module CPython's own loader imported
    (as `spec_from_file_location` or an editable install's finder gives it) is recorded from the
    bytes its loader reads, and fingerprinting then reads those after an edit."""
    path = tmp_path / "plain_loader.py"
    path.write_text('def value():\n    return "v1"\n')
    name = f"plain_loader_{uuid.uuid4().hex}"
    discovery.install_user_code_loader(str(tmp_path))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)

    path.write_text('def value():\n    return "v2, edited"\n')

    assert loaded_source.digests()[name] == _text(path, b'def value():\n    return "v1"\n')
    assert '"v1"' in loaded_source.getsource(module.value)


def test_recording_loader_uses_checked_source_over_a_timestamp_valid_pyc(
    tmp_path: pathlib.Path,
) -> None:
    """A direct `spec_from_file_location` source loader must not execute v1 bytecode while its
    recorder stores an edited v2 file with v1's size and timestamp."""
    path = tmp_path / "same_stat.py"
    path.write_text('def value():\n    return "alpha"\n')
    py_compile.compile(str(path), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    old = path.stat()
    path.write_text('def value():\n    return "bravo"\n')
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    discovery.install_user_code_loader(str(tmp_path))
    name = f"same_stat_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    assert module.value() == "bravo"
    assert loaded_source.digests()[name] == _text(path, b'def value():\n    return "bravo"\n')


def test_a_module_in_a_zip_is_recorded_from_the_zip(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "lib.zip"
    name = f"zipped_{uuid.uuid4().hex}"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(f"{name}.py", 'def value():\n    return "v1"\n')
    discovery.install_user_code_loader(str(tmp_path))
    monkeypatch.syspath_prepend(str(archive))
    module = importlib.import_module(name)

    assert '"v1"' in loaded_source.getsource(module.value)
    assert not loaded_source.digests()[name].endswith("\0")


def test_a_sourceless_module_is_recorded_as_unreadable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `.pyc` with no source holds code no one can read back: it is recorded with no digest,
    and a stage that uses it is never trusted, even in the process that loaded it."""
    name = f"sourceless_{uuid.uuid4().hex}"
    source = tmp_path / f"{name}.py"
    source.write_text('def value():\n    return "v1"\n')
    compiled = tmp_path / f"{name}.pyc"
    py_compile.compile(str(source), cfile=str(compiled), doraise=True)
    source.unlink()
    # Import through the normal path with the recorder active, so the RecordingLoader wraps it.
    discovery.install_user_code_loader(str(tmp_path))
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    monkeypatch.setitem(sys.modules, name, module)

    assert loaded_source._record_fields(loaded_source.digests()[name])[1] == "", "no digest"
    assert _reason(name).startswith(_untrusted(importlib.machinery.SourcelessFileLoader))
    edited, unreadable = loaded_source.check_stage({f"func:{name}.value": "x"}, (), set(), "", None)
    assert (edited, unreadable) == ([], [name])


def test_an_unreadable_record_made_while_the_module_ran_does_not_stand(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker's import hook records the modules an import names (`record_modules`), so a
    module whose body imports a submodule is recorded unreadable while its loader still runs it.
    That record is no recorder's judgment of the loader: once the module ran, its record names
    the loader Pivot does not trust."""
    name = f"midexec_{uuid.uuid4().hex}"
    path = tmp_path / f"{name}.py"
    path.write_text("from pivot import loaded_source\n\nloaded_source.record_modules([__name__])\n")
    proxy = _ProxyLoader(importlib.machinery.SourceFileLoader(name, str(path)))

    _import_through_the_recorder(name, proxy, monkeypatch)

    assert _reason(name).startswith(_untrusted(_ProxyLoader))


def test_a_stage_uses_modules_its_manifest_hashes_or_it_imported(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the modules a stage used are compared: one whose code its manifest hashes, its
    loaders' included, or one it imported while it ran. A by-name `ext:` entry (a helper whose
    body never reruns its callers), a `module:` coverage entry and an output field named like a
    kind (`out:p/a:func:tag`) are not uses of the module's code."""
    helper = _load(tmp_path / "helper.py", "def value():\n    return 1\n", monkeypatch)
    name = helper.__name__
    edited_record = {name: f"{(tmp_path / 'helper.py').resolve()}\0{'0' * 16}"}
    loaded_source.set_coordinator(edited_record)
    token = loaded_source._token_of(edited_record)

    def check(manifest: dict[str, str], imported: set[str]) -> list[str]:
        return loaded_source.check_stage(manifest, {"p/a:func"}, imported, token, None)[0]

    assert check({f"func:{name}.value": "h"}, set()) == [name]
    assert check({f"dep:data:loader:{name}.Reader:load": "h"}, set()) == [name]
    assert check({f"const:{name}.SCALE": "2"}, set()) == [name]
    assert check({}, {name}) == [name], "imported while the stage ran"
    assert check({f"ext:{name}.value": f"{name}.value", f"module:{name}": ""}, set()) == []
    assert check({f"out:p/a:func:{name}": "data", f"wire:func:{name}": "x"}, set()) == []
    assert check({"self:unrelated": "h"}, set()) == [], "another stage's module is not compared"


def test_check_stage_compares_by_module_name_and_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker that loads another file for a module name than the coordinator did (a new
    package shadowing `helpers.py`) ran other code, even with the same bytes."""
    shadow = tmp_path / "pkg"
    shadow.mkdir()
    data = b"VALUE = 1\n"
    module = _load(shadow / "__init__.py", data.decode(), monkeypatch)
    name = module.__name__
    coordinator = {name: _text(tmp_path / "module.py", data)}
    loaded_source.set_coordinator(coordinator)

    edited, _ = loaded_source.check_stage(
        {}, (), {name}, loaded_source._token_of(coordinator), None
    )

    assert edited == [name]


def test_check_stage_uses_digests_a_stage_carries(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The coordinator loaded user code after these workers started, so the stage carries the
    records it was fingerprinted against, and the worker compares with them."""
    shared = _load(tmp_path / "shared.py", "VALUE = 2\n", monkeypatch)
    started_with = {shared.__name__: _text(tmp_path / "shared.py", b"VALUE = 2\n")}
    loaded_source.set_coordinator(started_with)
    sent = {shared.__name__: _text(tmp_path / "shared.py", b"VALUE = 1\n"), "other": "/o.py\0x"}

    assert loaded_source.check_stage({}, (), {shared.__name__}, "later", sent)[0] == [
        shared.__name__
    ]
    assert loaded_source.check_stage(
        {}, (), {shared.__name__}, loaded_source._token_of(started_with), None
    ) == ([], [])


def test_check_stage_counts_every_used_module_when_the_coordinator_moved_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage sent with a token other than the one the worker started with, and without the
    records, cannot be checked: every module it used that the worker loaded counts as edited, so
    it reruns rather than reusing. A module it did not use does not count."""
    shared = _load(tmp_path / "shared.py", "VALUE = 2\n", monkeypatch)
    other = _load(tmp_path / "other.py", "VALUE = 3\n", monkeypatch)
    loaded_source.set_coordinator(loaded_source.digests())

    edited, _ = loaded_source.check_stage({}, (), {shared.__name__}, "a-later-token", None)

    assert edited == [shared.__name__]
    assert other.__name__ not in edited


def test_a_stage_carries_digests_only_after_the_record_changed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Workers get the records once, in their initializer arguments; a stage carries only the
    token until the coordinator loads more user code."""
    _load(tmp_path / "one.py", "VALUE = 1\n", monkeypatch)

    kwargs = executor_core._requested_reusable_executor_kwargs(None, None)
    initargs = cast("tuple[object, ...]", kwargs["initargs"])

    assert initargs[2] == loaded_source.digests()
    assert loaded_source.digests_for_stage() is None

    _load(tmp_path / "two.py", "VALUE = 2\n", monkeypatch)

    assert loaded_source.digests_for_stage() == loaded_source.digests()


class _TransformingLoader(importlib.machinery.SourceFileLoader):
    """A source loader subclass, as a tool that rewrites source before compiling it has."""


def _import_before_recorder(
    path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> types.ModuleType:
    """Import `path` as a plain `sys.path` import does, with CPython's source file loader and no
    recorder installed: what `sitecustomize` or a `.pth` import line does before Pivot starts."""
    name = f"unseen_{uuid.uuid4().hex}"
    spec = discovery._original_spec_from_file_location(name, path)
    assert spec is not None and type(spec.loader) is importlib.machinery.SourceFileLoader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _started_now(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have this process start now, so every file written before counts as unchanged since."""
    started = time.time_ns() + loaded_source._CHANGE_TIME_SLACK_NS
    monkeypatch.setattr(loaded_source, "_process_start_ns", lambda: started)


def _reason(name: str) -> str:
    return loaded_source._record_fields(loaded_source.digests()[name])[2]


def _unseen(why: str) -> str:
    """The reason recorded for a module no recorder saw compile, for `why`."""
    return loaded_source._unseen_reason(why)


def _loader_named(loader_class: type) -> str:
    return f"its loader, {loader_class.__module__}.{loader_class.__qualname__}"


def test_a_module_imported_before_the_recorder_is_recorded_from_its_unchanged_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module imported before Pivot installed its recorder, whose file and bytecode have not
    changed since the process started, is recorded from its file: those bytes are the ones it was
    compiled from, and fingerprinting keeps reading them after an edit."""
    path = tmp_path / "preloaded.py"
    data = b'def value():\n    return "v1"\n'
    path.write_bytes(data)
    module = _import_before_recorder(path, monkeypatch)
    _started_now(monkeypatch)

    loaded_source.record_unseen_modules()
    path.write_text('def value():\n    return "v2, edited"\n')

    assert loaded_source.digests()[module.__name__] == _text(path, data)
    assert '"v1"' in loaded_source.getsource(module.value)


def test_a_module_whose_file_changed_since_the_process_started_is_unreadable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The file was written after this process started, as an edit during a run's startup is, so
    Pivot cannot show the module holds the file's code: it is unreadable, a stage that uses it is
    never reused, and the reason is logged once per process, not once per stage."""
    path = tmp_path / "preloaded.py"
    path.write_text('def value():\n    return "v1"\n')
    module = _import_before_recorder(path, monkeypatch)
    name = module.__name__

    loaded_source.record_unseen_modules()

    assert loaded_source.digests()[name] == (
        f"{path.resolve()}\0\0{_unseen('its file changed after this process started')}"
    )
    assert loaded_source.digest(str(path)) is None
    with caplog.at_level(logging.WARNING, logger="pivot.loaded_source"):
        for _ in range(2):
            assert loaded_source.check_stage({f"func:{name}.value": "h"}, (), set(), "", None) == (
                [],
                [name],
            )
    warnings = [r.getMessage() for r in caplog.records if r.name == "pivot.loaded_source"]
    assert len(warnings) == 1, warnings
    assert f"Pivot cannot trust the code of user module '{name}'" in warnings[0]
    assert "pivot did not see it compile" in warnings[0]
    assert "because its file changed after this process started" in warnings[0]
    assert "Fix: import it from the pipeline or from a stage instead" in warnings[0]


def test_a_module_another_loader_loaded_before_the_recorder_is_unreadable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only CPython's own source file loader is known to run its file's text; a subclass may
    transform it, so its file says nothing about the module's code."""
    path = tmp_path / "transformed.py"
    path.write_text("VALUE = 1\n")
    name = f"transformed_{uuid.uuid4().hex}"
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))  # removed after the test
    _import_with(name, _TransformingLoader(name, str(path)), str(path))
    _started_now(monkeypatch)

    loaded_source.record_unseen_modules()

    assert _reason(name) == _unseen(
        f"{_loader_named(_TransformingLoader)}, is not CPython's source file loader"
    )


def _leave_stale_bytecode(path: pathlib.Path) -> None:
    """Leave `path` returning "bravo", with mtime-checked bytecode returning "alpha" that CPython's
    check accepts for it: an edit that keeps the size and puts the mtime back."""
    path.write_text('def value():\n    return "alpha"\n')
    py_compile.compile(str(path), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    old = path.stat()
    path.write_text('def value():\n    return "bravo"\n')
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))


class _CachingSourceLoader(importlib.abc.SourceLoader):
    """A loader built on CPython's `SourceLoader` that is no `SourceFileLoader`: with `path_stats`,
    its `get_code` runs cached bytecode that matches the source's size and whole-second mtime."""

    _path: str

    def __init__(self, fullname: str, path: str) -> None:
        self._path = path

    @override
    def get_filename(self, fullname: str) -> str:
        return self._path

    @override
    def get_data(self, path: str) -> bytes:
        return pathlib.Path(path).read_bytes()

    @override
    def path_stats(self, path: str) -> dict[str, float]:
        status = os.stat(path)
        return {"mtime": status.st_mtime, "size": status.st_size}


class _LoadModuleOnlyLoader:
    """A PEP 302 loader with `load_module` and no `exec_module`, which CPython 3.13 still imports,
    with an `ImportWarning`."""

    _path: str

    def __init__(self, path: str) -> None:
        self._path = path

    def get_filename(self, fullname: str) -> str:
        return self._path

    def load_module(self, fullname: str) -> types.ModuleType:
        module = types.ModuleType(fullname)
        module.__file__ = self._path
        module.__loader__ = self
        sys.modules[fullname] = module
        exec(compile(pathlib.Path(self._path).read_bytes(), self._path, "exec"), vars(module))
        return module


class _ProxyLoader(importlib.abc.Loader):
    """dd-trace-py's `_ImportHookChainedLoader`: its own `create_module` and `exec_module`, and
    every other attribute (`get_data` included) taken from the loader it wraps."""

    _loader: importlib.abc.Loader

    def __init__(self, loader: importlib.abc.Loader) -> None:
        self._loader = loader

    def __getattr__(self, name: str) -> object:
        return getattr(self._loader, name)

    @override
    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        return self._loader.create_module(spec)

    @override
    def exec_module(self, module: types.ModuleType) -> None:
        self._loader.exec_module(module)


class _ComposedLoader(importlib.abc.Loader):
    """A loader whose `get_data` reads the file and whose `exec_module` runs CPython's
    `SourceFileLoader` inside it."""

    _path: str

    def __init__(self, fullname: str, path: str) -> None:
        self._path = path

    def get_filename(self, fullname: str) -> str:
        return self._path

    def get_data(self, path: str) -> bytes:
        return pathlib.Path(path).read_bytes()

    @override
    def exec_module(self, module: types.ModuleType) -> None:
        importlib.machinery.SourceFileLoader(module.__name__, self._path).exec_module(module)


@final
class _BootstrapLoader(_bootstrap_external.FileLoader, _bootstrap_external.SourceLoader):
    """CPython's own definition of `SourceFileLoader`, its private bases and methods, in a class
    that is no `SourceFileLoader` and that `isinstance` does not see as an
    `importlib.abc.SourceLoader`."""

    path_stats = _bootstrap_external.SourceFileLoader.path_stats
    set_data = _bootstrap_external.SourceFileLoader.set_data


class _FileCacheLoader(importlib.abc.FileLoader):
    """pytest's assertion rewriter's model: a `FileLoader` that is no `SourceLoader` and runs its
    own cached bytecode while the cache's header matches the source's whole-second mtime and
    size."""

    @override
    def get_source(self, fullname: str) -> str:
        return self.get_data(self.path).decode()

    @override
    def get_code(self, fullname: str) -> types.CodeType:
        status = os.stat(self.path)
        cached = pathlib.Path(importlib.util.cache_from_source(self.path))
        stamp = (int(status.st_mtime) & 0xFFFFFFFF).to_bytes(4, "little") + (
            status.st_size & 0xFFFFFFFF
        ).to_bytes(4, "little")
        if cached.exists() and cached.read_bytes()[8:16] == stamp:
            return cast("types.CodeType", marshal.loads(cached.read_bytes()[16:]))
        return compile(self.get_data(self.path), self.path, "exec", dont_inherit=True)


class _ServingFinder(importlib.abc.MetaPathFinder):
    """A finder ahead of `sys.path`'s that serves one module with a given loader, as an import
    hook does; with `location`, it builds the spec itself (`spec_from_file_location`), naming
    that origin."""

    _name: str
    _loader: object
    _location: str | None

    def __init__(self, name: str, loader: object, location: str | None = None) -> None:
        self._name = name
        self._loader = loader
        self._location = location

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != self._name:
            return None
        loader = cast("importlib.abc.Loader", self._loader)
        if self._location is not None:
            return importlib.util.spec_from_file_location(fullname, self._location, loader=loader)
        return importlib.util.spec_from_loader(fullname, loader)


class _ChainFinder(importlib.abc.MetaPathFinder):
    """dd-trace-py's `ModuleWatchdog.find_spec`: find one module with the other finders on
    `sys.meta_path`, Pivot's recorder among them, and wrap the loader found in `_ProxyLoader`."""

    _name: str
    _finding: bool = False

    def __init__(self, name: str) -> None:
        self._name = name

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != self._name or self._finding:
            return None
        self._finding = True
        try:
            for finder in sys.meta_path:
                find_spec = None if finder is self else getattr(finder, "find_spec", None)
                spec = None if find_spec is None else find_spec(fullname, path, target)
                if isinstance(spec, importlib.machinery.ModuleSpec):
                    if isinstance(spec.loader, importlib.abc.Loader):
                        spec.loader = _ProxyLoader(spec.loader)
                    return spec
            return None
        finally:
            self._finding = False


def _import_through_the_recorder(
    name: str, loader: object, monkeypatch: pytest.MonkeyPatch, location: str | None = None
) -> types.ModuleType:
    """Import `name`, served by `loader` (with a spec naming `location`, if given), with the
    module recorder installed, as a discovery or a worker imports a module an import hook
    serves."""
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))  # removed after the test
    del sys.modules[name]
    # restore_import_machinery undoes it
    sys.meta_path.insert(0, _ServingFinder(name, loader, location))
    discovery._install_module_recorder()
    try:
        return importlib.import_module(name)
    finally:
        discovery._uninstall_module_recorder()


def _untrusted(loader_class: type) -> str:
    """The start of the reason recorded for a module `loader_class` executed."""
    return f"{_loader_named(loader_class)}, is not one pivot can show runs the source it reads"


def _proxy_around_cpythons_loader(name: str, path: str) -> _ProxyLoader:
    return _ProxyLoader(importlib.machinery.SourceFileLoader(name, path))


@pytest.mark.parametrize(
    "make_loader",
    [
        pytest.param(_TransformingLoader, id="source-file-loader-subclass"),
        pytest.param(_CachingSourceLoader, id="source-loader"),
        pytest.param(_proxy_around_cpythons_loader, id="proxy"),
        pytest.param(_ComposedLoader, id="runs-cpythons-loader-inside"),
        pytest.param(_BootstrapLoader, id="private-source-loader-bases"),
        pytest.param(_FileCacheLoader, id="file-loader-with-its-own-cache"),
    ],
)
def test_a_module_a_loader_pivot_cannot_vouch_for_loads_through_the_recorder_is_unreadable(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    make_loader: Callable[[str, str], object],
) -> None:
    """Pivot trusts a loader's source only where it can show that loader runs it: CPython's
    `SourceFileLoader`, which it replaces, a zip importer that compiled the `.py` member, and its
    own loader run inside another. Each loader here runs the earlier bytecode while its
    `get_data` gives the edited file: a `SourceFileLoader` subclass, another `SourceLoader`, a
    proxy around CPython's loader, a loader that runs CPython's inside it, CPython's own
    definition of `SourceFileLoader` on its private bases, and a `FileLoader` that caches its own
    bytecode. Each module is unreadable, with a reason that names its loader: a stage that uses
    it reruns, and never reports the earlier code's output as cached."""
    path = tmp_path / "hooked.py"
    _leave_stale_bytecode(path)
    name = f"hooked_{uuid.uuid4().hex}"
    loader = make_loader(name, str(path))

    module = _import_through_the_recorder(name, loader, monkeypatch)

    assert module.value() == "alpha", "the import ran the earlier bytecode"
    assert type(vars(module)["__spec__"].loader) is discovery._RecordingLoader
    assert loaded_source.digests()[name].startswith(
        f"{path.resolve()}\0\0{_untrusted(type(loader))}"
    )
    assert _reason(name).endswith(
        "Fix: import the module without that loader, or accept the reruns"
    )


def test_a_loader_that_wraps_pivots_own_keeps_the_source_pivot_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finder that finds a module through the rest of `sys.meta_path`, Pivot's recorder among
    them, and wraps the loader it gets, as dd-trace-py's ModuleWatchdog does, runs Pivot's loader
    inside its own. The source that loader recorded stands: the module stays readable, recorded
    from the bytes it compiled, not the earlier bytecode."""
    name = f"chained_{uuid.uuid4().hex}"
    path = tmp_path / f"{name}.py"
    _leave_stale_bytecode(path)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.meta_path.insert(0, _ChainFinder(name))  # restore_import_machinery undoes it
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))  # removed after the test
    del sys.modules[name]
    discovery._install_module_recorder()
    try:
        module = importlib.import_module(name)
    finally:
        discovery._uninstall_module_recorder()

    assert type(vars(module)["__spec__"].loader._loader) is _ProxyLoader
    assert module.value() == "bravo", "Pivot's loader compiled the source"
    assert loaded_source.digests()[name] == _text(path, path.read_bytes())


def test_a_reload_an_untrusted_loader_runs_does_not_keep_the_earlier_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a record Pivot's loader made while this execution ran stands for it. The module was
    first imported with CPython's loader, which Pivot replaces and records; a reload through a
    proxy that runs no Pivot loader inside is unreadable, not trusted on that earlier record."""
    name = f"reloaded_{uuid.uuid4().hex}"
    path = tmp_path / f"{name}.py"
    path.write_text('def value():\n    return "alpha"\n')
    module = _import_through_the_recorder(
        name, importlib.machinery.SourceFileLoader(name, str(path)), monkeypatch
    )
    assert loaded_source.digests()[name] == _text(path, path.read_bytes())
    proxy = _ProxyLoader(importlib.machinery.SourceFileLoader(name, str(path)))
    sys.meta_path.insert(0, _ServingFinder(name, proxy))  # restore_import_machinery undoes it

    discovery._install_module_recorder()
    try:
        importlib.reload(module)
    finally:
        discovery._uninstall_module_recorder()

    assert _reason(name).startswith(_untrusted(_ProxyLoader))


def test_a_wrapper_around_a_loader_pivot_does_not_trust_names_the_inner_loader(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dd-trace-py-style wrapper finds the module through Pivot's recorder, which judges the
    loader it finds (a `SourceFileLoader` subclass) unreadable, and wraps that recorder. The
    record that inner recorder made stands, so the reason names the real loader, not the
    wrapper: the user is told which import hook to remove."""
    name = f"wrapped_{uuid.uuid4().hex}"
    path = tmp_path / f"{name}.py"
    path.write_text("VALUE = 1\n")
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))  # removed after the test
    del sys.modules[name]
    sys.meta_path.insert(0, _ServingFinder(name, _TransformingLoader(name, str(path))))
    sys.meta_path.insert(0, _ChainFinder(name))  # restore_import_machinery undoes both
    discovery._install_module_recorder()
    try:
        module = importlib.import_module(name)
    finally:
        discovery._uninstall_module_recorder()

    assert type(vars(module)["__spec__"].loader._loader) is _ProxyLoader
    assert _reason(name).startswith(_untrusted(_TransformingLoader))


def _zip_with_a_stale_pyc(archive: pathlib.Path, name: str) -> bytes:
    """Write `archive` holding `<name>.py`, returning "bravo", and a legacy `<name>.pyc`,
    returning "alpha", whose header matches the `.py` member's zip time and size, as a zipped
    `compileall -b` tree or an egg does; return the `.py` member's bytes. zipimport runs such a
    `.pyc` before the `.py` member."""
    source = b'def value():\n    return "bravo"\n'
    stamp = (2024, 1, 1, 0, 0, 0)
    code = compile(
        b'def value():\n    return "alpha"\n', f"{archive}/{name}.py", "exec", dont_inherit=True
    )
    header = (
        importlib.util.MAGIC_NUMBER
        + bytes(4)
        + (int(time.mktime((*stamp, 0, 0, -1))) & 0xFFFFFFFF).to_bytes(4, "little")
        + len(source).to_bytes(4, "little")
    )
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(zipfile.ZipInfo(f"{name}.py", date_time=stamp), source)
        zf.writestr(zipfile.ZipInfo(f"{name}.pyc", date_time=stamp), header + marshal.dumps(code))
    return source


def test_a_zip_module_run_from_its_bytecode_member_is_unreadable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """zipimport's own finder picks a module's `.pyc` member over its `.py` member when the
    `.pyc` header matches the `.py` member's zip time and size, and names it as the spec's
    origin. The module then runs that bytecode, not the `.py` text: it is unreadable, with the
    bytecode member named. A zip with only the `.py` member stays readable
    (`test_a_module_in_a_zip_is_recorded_from_the_zip`)."""
    archive = tmp_path / "lib.zip"
    name = f"zipped_{uuid.uuid4().hex}"
    _zip_with_a_stale_pyc(archive, name)
    discovery.install_user_code_loader(str(tmp_path))
    monkeypatch.syspath_prepend(str(archive))

    module = importlib.import_module(name)

    assert module.value() == "alpha", "zipimport ran the bytecode member"
    assert _reason(name).startswith(
        f"its zip importer ran the bytecode member {archive}{os.sep}{name}.pyc"
    )


def test_a_zip_module_whose_spec_names_its_py_member_runs_the_source_pivot_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finder can build a zip module's spec itself, naming the `.py` member as its origin
    (`spec_from_file_location(..., loader=zipimporter(archive))`). zipimport's own `exec_module`
    ignores the origin: it searches the archive again and runs the matching `.pyc` member. Pivot
    compiles and runs the `.py` member's bytes it read, so the module runs the source Pivot
    recorded."""
    archive = tmp_path / "lib.zip"
    name = f"zipped_{uuid.uuid4().hex}"
    source = _zip_with_a_stale_pyc(archive, name)

    module = _import_through_the_recorder(
        name, zipimport.zipimporter(str(archive)), monkeypatch, f"{archive}{os.sep}{name}.py"
    )

    assert module.value() == "bravo", "Pivot ran the .py member, not zipimport's .pyc"
    assert loaded_source._record_fields(loaded_source.digests()[name])[1] == (
        xxhash.xxh64(source).hexdigest()
    )


def test_a_zip_rewritten_after_pivot_read_its_member_runs_the_bytes_pivot_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive is rewritten in place, keeping its layout, after Pivot read the module's
    `.py` member and before the module runs. zipimport would read the member again from the
    rewritten file; Pivot runs the bytes it read, so the module holds the code Pivot recorded."""
    archive = tmp_path / "lib.zip"
    rewritten = tmp_path / "rewritten.zip"
    name = f"zipped_{uuid.uuid4().hex}"
    stamp = (2024, 1, 1, 0, 0, 0)
    for path, value in ((archive, "alpha"), (rewritten, "bravo")):
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr(
                zipfile.ZipInfo(f"{name}.py", date_time=stamp),
                f'def value():\n    return "{value}"\n',
            )
    read = zipimport.zipimporter.get_data

    def read_then_rewrite(self: zipimport.zipimporter, pathname: str) -> bytes:
        data = read(self, pathname)
        archive.write_bytes(rewritten.read_bytes())
        return data

    monkeypatch.setattr(zipimport.zipimporter, "get_data", read_then_rewrite)
    discovery.install_user_code_loader(str(tmp_path))
    monkeypatch.syspath_prepend(str(archive))

    module = importlib.import_module(name)

    assert module.value() == "alpha", "the module runs the bytes Pivot read"
    assert loaded_source._record_fields(loaded_source.digests()[name])[1] == (
        xxhash.xxh64(b'def value():\n    return "alpha"\n').hexdigest()
    )


def test_a_legacy_load_module_only_loader_still_imports_with_the_recorder_installed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A PEP 302 loader with only `load_module` imports on CPython 3.13 (its import system warns,
    with an `ImportWarning`, that it falls back to `load_module`) and imports on main; wrapped by
    the recorder, its import failed. The recorder leaves it unwrapped, so it imports as without
    Pivot. No recorder sees the module compile, so it is judged as a module imported before the
    recorder: its loader is not CPython's, so it is unreadable."""
    path = tmp_path / "legacy.py"
    path.write_text("VALUE = 41\n")
    name = f"legacy_{uuid.uuid4().hex}"

    with pytest.warns(ImportWarning, match="exec_module"):
        module = _import_through_the_recorder(name, _LoadModuleOnlyLoader(str(path)), monkeypatch)
    _started_now(monkeypatch)
    loaded_source.record_unseen_modules()

    assert module.VALUE == 41
    assert _reason(name) == _unseen(
        f"{_loader_named(_LoadModuleOnlyLoader)}, is not CPython's source file loader"
    )


def test_stale_bytecode_the_import_ran_makes_the_module_unreadable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CPython checks mtime-checked bytecode by the source's size and whole-second mtime, so an
    edit that keeps both imports the earlier code. The file then does not hold the module's code,
    though Python's own check accepts the bytecode for it."""
    path = tmp_path / "stale.py"
    _leave_stale_bytecode(path)
    module = _import_before_recorder(path, monkeypatch)
    assert module.value() == "alpha", "the import ran the earlier bytecode"
    _started_now(monkeypatch)

    loaded_source.record_unseen_modules()

    assert _reason(module.__name__) == _unseen("its cached bytecode is not the code of its file")


@pytest.mark.parametrize(
    ("mode", "trusted"),
    [
        pytest.param(py_compile.PycInvalidationMode.TIMESTAMP, True, id="mtime-checked"),
        pytest.param(py_compile.PycInvalidationMode.CHECKED_HASH, False, id="checked-hash"),
    ],
)
def test_bytecode_written_after_the_process_started(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: py_compile.PycInvalidationMode,
    trusted: bool,
) -> None:
    """Bytecode written since the process started replaced the file the import saw. CPython's
    import writes mtime-checked bytecode only after rejecting the earlier file for this same
    source, so the module was then compiled from its file; another writer (Pivot's own loader
    writes checked-hash bytecode) may have replaced bytecode the import ran."""
    path = tmp_path / "rewritten.py"
    data = b'def value():\n    return "v1"\n'
    path.write_bytes(data)
    time.sleep(2 * loaded_source._CHANGE_TIME_SLACK_NS / 1e9)
    started = time.time_ns()
    monkeypatch.setattr(loaded_source, "_process_start_ns", lambda: started)
    py_compile.compile(str(path), invalidation_mode=mode)
    module = _import_before_recorder(path, monkeypatch)

    loaded_source.record_unseen_modules()

    assert loaded_source.digests()[module.__name__] == (
        _text(path, data)
        if trusted
        else f"{path.resolve()}\0\0{_unseen('its bytecode file changed after this process started')}"
    )


def test_a_module_imported_without_bytecode_is_recorded_unless_bytecode_was_removed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no bytecode file, and none removed since the process started, the import compiled
    the file. Bytecode removed since then may be what the import ran."""
    kept = tmp_path / "kept" / "nobytecode.py"
    kept.parent.mkdir()
    kept.write_text("VALUE = 1\n")
    removed = tmp_path / "removed" / "nobytecode.py"
    removed.parent.mkdir()
    removed.write_text("VALUE = 1\n")
    py_compile.compile(str(removed), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    time.sleep(2 * loaded_source._CHANGE_TIME_SLACK_NS / 1e9)
    started = time.time_ns()
    monkeypatch.setattr(loaded_source, "_process_start_ns", lambda: started)
    pathlib.Path(importlib.util.cache_from_source(str(removed))).unlink()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    kept_module = _import_before_recorder(kept, monkeypatch)
    removed_module = _import_before_recorder(removed, monkeypatch)

    loaded_source.record_unseen_modules()

    assert loaded_source.digests()[kept_module.__name__] == _text(kept, b"VALUE = 1\n")
    assert _reason(removed_module.__name__) == _unseen(
        "its bytecode directory changed after this process started"
    )


def test_prune_forgets_what_record_unseen_modules_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module no recorder saw compile is judged at each discovery: the end of an import
    session forgets its record, though the module stays loaded."""
    path = tmp_path / "preloaded.py"
    path.write_text("VALUE = 1\n")
    module = _import_before_recorder(path, monkeypatch)
    _started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    assert module.__name__ in loaded_source.digests()

    loaded_source.prune()

    assert module.__name__ not in loaded_source.digests()
    loaded_source.record_unseen_modules()
    assert module.__name__ in loaded_source.digests(), "the next discovery records it again"


def test_a_worker_logs_the_coordinators_reason_for_an_unseen_module(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The coordinator's record of a module it could not vouch for carries the reason, so the
    worker whose stage uses the module says why the stage is not reused."""
    name = "coordinator_only"
    records = {
        name: f"{tmp_path / 'm.py'}\0\0{_unseen('its file changed after this process started')}"
    }
    loaded_source.set_coordinator(records)

    with caplog.at_level(logging.WARNING, logger="pivot.loaded_source"):
        checked = loaded_source.check_stage(
            {f"func:{name}.value": "h"}, (), set(), loaded_source._token_of(records), None
        )

    assert checked == ([], [name])
    assert f"Pivot cannot trust the code of user module '{name}'" in caplog.text
    assert "because its file changed after this process started" in caplog.text


def test_process_start_is_never_after_the_process_started() -> None:
    """A file changed after the process started must not count as unchanged since: the start
    Pivot reads may be early, never late."""
    before = time.time_ns()
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "import time\nnow = time.time_ns()\nfrom pivot import loaded_source\n"
            + "print(now, loaded_source._process_start_ns())",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    now, started = (int(field) for field in done.stdout.split())

    assert before - loaded_source._CHANGE_TIME_SLACK_NS <= started <= now


def test_a_forward_clock_step_after_an_edit_cannot_show_the_edit_came_before_the_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The module was imported when the process started and its file was edited 0.1 s later;
    then the wall clock stepped 1.9 s forward (an NTP step), which moves a start computed from the
    wall clock 1.9 s later, past the edit. Inside the 2 s margin the file still counts as changed
    since the start: the module holds v1, the file v2, and the record is not the file's bytes."""
    path = tmp_path / "stepped.py"
    path.write_text('def value():\n    return "v1"\n')
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    module = _import_before_recorder(path, monkeypatch)
    path.write_text('def value():\n    return "v2, edited"\n')
    edited = max(path.stat().st_ctime_ns, path.lstat().st_ctime_ns)
    started = edited - 100_000_000 + 1_900_000_000
    monkeypatch.setattr(loaded_source, "_process_start_ns", lambda: started)

    loaded_source.record_unseen_modules()

    assert module.value() == "v1"
    assert _reason(module.__name__) == _unseen("its file changed after this process started")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the boot clock")
@pytest.mark.parametrize(
    ("step_s", "earlier_s"), [(5, 5), (-5, 0)], ids=["forward-step", "backward-step"]
)
def test_a_step_of_the_wall_clock_after_import_never_moves_the_start_later(
    monkeypatch: pytest.MonkeyPatch, step_s: int, earlier_s: int
) -> None:
    """The start is the boot's wall-clock time plus the time from boot to the start. A forward
    step of the wall clock after Pivot was imported would move it later by the step, so an edit
    made before the step could read as older than the start: the boot's wall-clock time stays as
    it was at import. A backward step moves the start earlier, which only makes more files count
    as changed since it."""
    # Both calls read one instant: the wall clock, the boot clock and the process start are fixed.
    wall_ns = time.time_ns()
    boot_clock_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    stat = pathlib.Path("/proc/self/stat").read_text()

    def boot_clock(clock: int) -> int:
        return boot_clock_ns

    def open_stat(path: str) -> io.StringIO:
        return io.StringIO(stat)

    monkeypatch.setattr(time, "time_ns", lambda: wall_ns)
    monkeypatch.setattr(time, "clock_gettime_ns", boot_clock)
    monkeypatch.setattr(loaded_source, "open", open_stat, raising=False)
    wall_at_boot = wall_ns - boot_clock_ns
    monkeypatch.setattr(loaded_source, "_WALL_AT_BOOT_ON_IMPORT_NS", wall_at_boot)
    started = loaded_source._process_start_ns()
    # The wall clock read `step_s` less at import than now: it stepped by `step_s` since.
    monkeypatch.setattr(
        loaded_source, "_WALL_AT_BOOT_ON_IMPORT_NS", wall_at_boot - step_s * 1_000_000_000
    )
    stepped = loaded_source._process_start_ns()

    assert started is not None and stepped is not None
    assert started - stepped == earlier_s * 1_000_000_000, (started, stepped)


def test_a_forked_process_cannot_vouch_for_modules_its_parent_loaded() -> None:
    """A process forked without exec holds the modules its parent imported before it started,
    so its own start time says nothing about when they were compiled."""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os\nfrom pivot import loaded_source\n"
            + "assert loaded_source._process_start_ns() is not None\n"
            + "pid = os.fork()\n"
            + "if pid == 0:\n"
            + "    os._exit(0 if loaded_source._process_start_ns() is None else 1)\n"
            + "_, status = os.waitpid(pid, 0)\n"
            + "raise SystemExit(os.waitstatus_to_exitcode(status))\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr


def test_a_worker_judges_the_modules_it_imported_before_its_initializer(
    tmp_path: pathlib.Path,
) -> None:
    """A worker imports what `sitecustomize` or a `.pth` line imports before loky runs its
    initializer, so `core._init_worker` judges those modules by discovery's rule: one whose file
    changed after the worker started is unreadable there, with the reason. Run in a child
    process, which the initializer's import hooks and signal handlers may change."""
    path = tmp_path / "worker_preloaded.py"
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import os, pathlib, sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            + f"pathlib.Path({str(path)!r}).write_text('VALUE = 1\\n')\n"
            + "import worker_preloaded\nfrom pivot import loaded_source\n"
            + "from pivot.executor import core\ncore._init_worker(os.getppid(), None, {})\n"
            + "print(repr(loaded_source.digests()['worker_preloaded']))\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == repr(
        f"{path.resolve()}\0\0{_unseen('its file changed after this process started')}"
    )


def _stage_info(func: object, coordinator: dict[str, str]) -> worker.WorkerStageInfo:
    """The fields of a stage `worker._untrusted_modules` reads, sent with `coordinator`'s token."""
    fields = cast(
        "object",
        {
            "func": func,
            "no_fingerprint": False,
            "loaded_sources_token": loaded_source._token_of(coordinator),
        },
    )
    return cast("worker.WorkerStageInfo", fields)


def test_a_stage_checks_the_module_that_defines_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage defined outside the project root reaches a worker by reference, so the worker
    imports its module by name. Its manifest hashes its body under `self:`, which names no
    module, so the module that defines it is what tells the worker that it holds other code than
    the coordinator fingerprinted."""
    path = tmp_path / "stage_module.py"
    module = _load(path, "def stage():\n    return 'v2'\n", monkeypatch)
    coordinator = {module.__name__: f"{path.resolve()}\0{'0' * 16}"}
    loaded_source.set_coordinator(coordinator)

    edited, _ = worker._untrusted_modules(
        _stage_info(module.stage, coordinator),
        {"self:stage": "h"},
        frozenset(),
        worker._StageImports(covered=frozenset()),
        tmp_path / "project",
    )

    assert edited == [module.__name__]


def test_a_stage_checks_the_modules_it_imported_while_it_ran(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module the stage imported while it ran, already loaded in the worker, is used even when
    the stage's manifest hashes none of its code: the worker holding another version than the
    coordinator makes the stage untrusted."""
    stage_path = tmp_path / "stage_module.py"
    stage_module = _load(stage_path, "def stage():\n    return 1\n", monkeypatch)
    imported_path = tmp_path / "imported_module.py"
    imported = _load(imported_path, "VALUE = 2\n", monkeypatch)
    coordinator = {
        stage_module.__name__: _text(stage_path, b"def stage():\n    return 1\n"),
        imported.__name__: f"{imported_path.resolve()}\0{'0' * 16}",
    }
    loaded_source.set_coordinator(coordinator)

    edited, _ = worker._untrusted_modules(
        _stage_info(stage_module.stage, coordinator),
        {},
        frozenset(),
        worker._StageImports(covered=frozenset(), imported={imported.__name__}),
        tmp_path,
    )

    assert edited == [imported.__name__]


@pytest.mark.parametrize(
    ("changed_since_start", "expected"),
    [(True, (list[str](), ["direct"])), (False, (["direct"], list[str]()))],
    ids=["file-changed-since-the-worker-started", "file-older-than-the-worker"],
)
def test_a_worker_judges_a_module_a_loader_called_directly_loaded(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_since_start: bool,
    expected: tuple[list[str], list[str]],
) -> None:
    """A stage's module loads a helper with a `SourceFileLoader` it calls itself, which no
    recorder wraps. After the stage the worker judges it as discovery judges a module imported
    before the recorder, and compares it with the coordinator's record: a file changed since the
    worker started is unreadable, and an older one whose bytes differ from what the coordinator
    recorded is edited."""
    stage_path = tmp_path / "stage_module.py"
    stage_module = _load(stage_path, "def stage():\n    return 1\n", monkeypatch)
    helper = tmp_path / "direct.py"
    helper.write_text("VALUE = 2\n")
    if not changed_since_start:
        _started_now(monkeypatch)
    monkeypatch.setitem(sys.modules, "direct", types.ModuleType("direct"))  # removed after
    _import_with("direct", importlib.machinery.SourceFileLoader("direct", str(helper)), str(helper))
    coordinator = {
        stage_module.__name__: _text(stage_path, b"def stage():\n    return 1\n"),
        "direct": _text(helper, b"VALUE = 1\n"),
    }
    loaded_source.set_coordinator(coordinator)

    checked = worker._untrusted_modules(
        _stage_info(stage_module.stage, coordinator),
        {"const:direct.VALUE": "h"},
        frozenset(),
        worker._StageImports(covered=frozenset()),
        tmp_path,
    )

    assert checked == expected


def test_a_process_without_the_coordinators_records_judges_no_module_after_a_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`execute_stage` called in a host process (a test, or a program that runs stages itself)
    ran the code it fingerprinted, and the host's own loader may have loaded its modules
    (pytest's assertion rewriter is not CPython's source file loader). Judged by discovery's
    rule they would be unreadable, and every stage that uses one would rerun on every run."""
    stage_path = tmp_path / "stage_module.py"
    stage_module = _load(stage_path, "def stage():\n    return 1\n", monkeypatch)
    hosted = tmp_path / "hosted.py"
    hosted.write_text("VALUE = 1\n")
    name = f"hosted_{uuid.uuid4().hex}"
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))  # removed after the test
    _import_with(name, _TransformingLoader(name, str(hosted)), str(hosted))

    checked = worker._untrusted_modules(
        _stage_info(stage_module.stage, {}),
        {f"const:{name}.VALUE": "h"},
        frozenset(),
        worker._StageImports(covered=frozenset(), imported={name}),
        tmp_path,
    )

    assert checked == ([], [])
    assert name not in loaded_source.digests()


def _hidden_description(name: str) -> str:
    """Find expected library locations independently of Pivot's candidate and origin helpers."""
    spec = importlib.util.find_spec(name)
    assert spec is not None, name
    if spec.has_location:
        assert spec.origin is not None
        return os.path.realpath(spec.origin)
    assert spec.submodule_search_locations is not None, name
    return "a namespace package in " + ", ".join(
        sorted(os.path.realpath(entry) for entry in spec.submodule_search_locations)
    )


def _assert_hidden_details(message: str, items: Sequence[str], reason: str | None = None) -> None:
    assert message.count(" would replace module ") == len(items), message
    assert [message.count(item) for item in items] == [1] * len(items), message
    assert message.count("Rename each of these files or folders.") == 1, message
    assert "child process" in message.lower(), message
    assert "working directory" in message.lower(), message
    assert "project folder" in message.lower(), message
    if reason is None:
        assert "could not" not in message.lower(), message
    else:
        assert reason.strip(), reason
        assert message.count(reason) == 1, message
        assert "could not" in message.lower(), message
        assert "confirm" in message.lower(), message


def _hidden_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: Mapping[str, str],
    cwd: str = ".",
) -> pathlib.Path:
    root = tmp_path / "project"
    root.mkdir()
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (root / cwd).mkdir(exist_ok=True)
    monkeypatch.chdir(root / cwd)
    monkeypatch.syspath_prepend(root)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    return root


def _assert_hidden(root: pathlib.Path | None, modules: Sequence[str], items: Sequence[str]) -> None:
    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        loaded_source.refuse_hidden_dependencies(root, modules, executor_core.POOL_CHILDREN)
    _assert_hidden_details(str(caught.value), items)


_HIDDEN_EXTENSION = f"copy{importlib.machinery.EXTENSION_SUFFIXES[0]}"


@pytest.mark.parametrize(
    ("files", "entries", "direction", "cwd"),
    [
        pytest.param({"yaml/__init__.py": ""}, [("yaml/", "yaml")], "text", ".", id="row-1"),
        pytest.param({"random.py": ""}, [("random.py", "random")], "text", ".", id="row-2"),
        pytest.param({"copy.py": ""}, [("copy.py", "copy")], "text", ".", id="row-3"),
        pytest.param(
            {"calendar.py": ""}, [("calendar.py", "calendar")], "yaml-save", ".", id="row-4"
        ),
        pytest.param(
            {"pandas/__init__.py": ""}, [("pandas/", "pandas")], "yaml-save", ".", id="row-7"
        ),
        pytest.param(
            {"yaml/__init__.py": "", "random.py": ""},
            [("random.py", "random"), ("yaml/", "yaml")],
            "text",
            ".",
            id="row-8",
        ),
        pytest.param(
            {"random.pyc": "bad bytecode"}, [("random.pyc", "random")], "text", ".", id="row-9-pyc"
        ),
        pytest.param(
            {_HIDDEN_EXTENSION: "bad extension"},
            [(_HIDDEN_EXTENSION, "copy")],
            "text",
            ".",
            id="row-9-extension",
        ),
        pytest.param({"pivot/__init__.py": ""}, [("pivot/", "pivot")], "text", ".", id="row-10"),
        pytest.param({"ruamel/__init__.py": ""}, [("ruamel/", "ruamel")], "text", ".", id="row-11"),
        pytest.param(
            {"sub/random.py": ""}, [("sub/random.py", "random")], "text", "sub", id="row-14"
        ),
        pytest.param({"random.py": ""}, [("random.py", "random")], "text", "sub", id="row-15"),
    ],
)
def test_hidden_child_dependency_names_the_entry_and_library(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: Mapping[str, str],
    entries: list[tuple[str, str]],
    direction: str,
    cwd: str,
) -> None:
    """Rows 1-4, 7-11, 14-15: root and cwd candidates name exactly the dependencies they hide."""
    items = [
        f"{shown} would replace module '{name}' ({_hidden_description(name)})"
        for shown, name in entries
    ]
    modules: frozenset[str] = (
        loaders.YAML.imports_on_save if direction == "yaml-save" else loaders.Text.imports_on_save
    )
    root = _hidden_project(tmp_path, monkeypatch, files, cwd)
    _assert_hidden(root, tuple(modules), items)


@pytest.mark.parametrize(
    ("files", "direction", "cwd", "probes"),
    [
        pytest.param({"calendar.py": ""}, "text", ".", True, id="row-5"),
        pytest.param({"calendar.py": ""}, "yaml-load", ".", True, id="row-6"),
        pytest.param({"sub/csv.py": ""}, "text", "sub", True, id="row-16"),
        pytest.param({"yaml/data.txt": "data"}, "text", ".", False, id="row-17"),
        pytest.param({"time.py": ""}, "text", ".", False, id="row-18"),
        pytest.param({"mylib/__init__.py": ""}, "text", ".", False, id="row-19"),
        pytest.param({"src/yaml/__init__.py": ""}, "text", ".", False, id="row-20"),
        pytest.param({"html/__init__.py": "", "colorsys.py": ""}, "text", ".", True, id="row-22"),
    ],
)
def test_a_candidate_that_hides_no_child_import_is_allowed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    files: Mapping[str, str],
    direction: str,
    cwd: str,
    probes: bool,
) -> None:
    """Rows 5-6, 16-20, 22: no false refusal; no suspects means no probe at all."""
    modules: frozenset[str] = (
        loaders.YAML.imports_on_load | loaders.Text.imports_on_save
        if direction == "yaml-load"
        else loaders.Text.imports_on_save
    )
    root = _hidden_project(tmp_path, monkeypatch, files, cwd)
    spy = mocker.spy(loaded_source, "_probe_children")
    assert (
        loaded_source.refuse_hidden_dependencies(root, modules, executor_core.POOL_CHILDREN) is None
    )
    assert bool(spy.call_count) is probes


def test_the_managers_main_imports_are_checked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 12: replaying the coordinator's main script adds its click import to manager names."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    main = tmp_path / "main.py"
    main.write_text("import click\n")
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    _assert_hidden(root, (), [item])


def _helper_main_from_path(main: pathlib.Path) -> dict[str, str]:
    return {"init_main_from_path": str(main)}


def _helper_main_from_name(main: pathlib.Path) -> dict[str, str]:
    return {"init_main_from_name": main.stem}


@pytest.mark.parametrize(
    "preparation",
    [
        pytest.param(_helper_main_from_path, id="from-path"),
        pytest.param(_helper_main_from_name, id="from-name"),
    ],
)
def test_an_edited_main_is_probed_again(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    preparation: Callable[[pathlib.Path], dict[str, str]],
) -> None:
    """Rows 12 and 34: the next manager replays the main source as it is then, so the next
    check's names follow that source's content, not only its name or path."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    mains = tmp_path / "mains"
    mains.mkdir()
    main = mains / f"pivot_edited_main_{uuid.uuid4().hex}.py"
    main.write_text("pass\n")
    monkeypatch.setattr(loaded_source, "_main_preparation", lambda: preparation(main))
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.syspath_prepend(mains)
    monkeypatch.syspath_prepend(root)
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    main.write_text("import click\n")
    _assert_hidden(root, (), [item])


def test_an_edited_helper_of_main_is_probed_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Rows 12 and 34: the manager replays a main that imports a helper from outside the project
    and every library. Each check probes every child again, so the check after only the helper's
    content changes refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    helper_dir = tmp_path / "driver"
    helper_dir.mkdir()
    helper = helper_dir / "driver_helper.py"
    helper.write_text("pass\n")
    main = tmp_path / "main.py"
    main.write_text("import driver_helper\n")
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.setenv("PYTHONPATH", str(helper_dir))
    monkeypatch.syspath_prepend(helper_dir)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(loaded_source, "_probe_children")
    for _ in range(2):
        assert (
            loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
        )
    assert spy.call_count == 2, "each check probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    helper.write_text("import click\n")
    _assert_hidden(root, (), [item])
    assert spy.call_count == 3, "the helper's edit is measured by the next check's probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


# The manager's run of the coordinator's main. Each check probes every child again.

_HARMLESS_SUSPECTS = {"html/__init__.py": "", "colorsys.py": "", "click/__init__.py": ""}


def _probe_reason(spy: "MagicMock") -> str | None:
    """The failure reason the latest `_probe_children` call returned, None when it succeeded."""
    return cast("tuple[object, str | None]", spy.spy_return)[1]


def test_a_namespace_that_gains_an_init_is_probed_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row P1: main imports `driver_helpers`, a namespace package outside the project and every
    library. Each check probes every child again; once that folder gains an `__init__.py`, whose
    own imports the manager then runs, with the same package directories, the check refuses
    `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    external = tmp_path / "external"
    (external / "driver_helpers").mkdir(parents=True)
    main = tmp_path / "main.py"
    main.write_text("import driver_helpers\n")
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    root = _hidden_project(tmp_path, monkeypatch, _HARMLESS_SUSPECTS)
    monkeypatch.setenv("PYTHONPATH", str(external))
    monkeypatch.syspath_prepend(external)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(loaded_source, "_probe_children")
    for _ in range(2):
        assert (
            loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
        )
    assert spy.call_count == 2, "each check probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    (external / "driver_helpers" / "__init__.py").write_text("import click\nclick.echo\n")
    # A process that lives on reads the folder again once its listing changes; the test does not
    # wait for the folder's timestamp to move.
    importlib.invalidate_caches()
    _assert_hidden(root, (), [item])
    assert spy.call_count == 3, "the namespace's new __init__.py is measured by the next check"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


_RUNNER_FILES = {
    "runner.py": "import runner_util\n",
    "runner_util.py": 'import yaml\nVALUE = yaml.safe_load("1")\n',
    "calendar.py": "VALUE = 1\n",
}


def _runner_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, files: Mapping[str, str]
) -> pathlib.Path:
    """A project whose coordinator runs as `python -m runner` from the root: the root's
    `runner.py` imports the root helper `runner_util.py`, which imports PyYAML."""
    root = _hidden_project(tmp_path, monkeypatch, {**_RUNNER_FILES, **files})
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_name": "runner"}
    )
    return root


def test_a_main_module_in_the_root_runs_from_the_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row P2: the manager finds `runner` and its root helper where the coordinator found them,
    so no probe fails and the unused `calendar.py` of a Text-only pipeline is not refused."""
    root = _runner_project(tmp_path, monkeypatch, {})
    spy = mocker.spy(loaded_source, "_probe_children")
    assert (
        loaded_source.refuse_hidden_dependencies(
            root, loaders.Text.imports_on_save, executor_core.POOL_CHILDREN
        )
        is None
    )
    assert spy.call_count == 1
    assert _probe_reason(spy) is None, "no probe may fail"


def test_a_main_module_in_the_root_never_measures_a_project_suspect(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P3: with `yaml/` also in the root, the run of `runner` still imports PyYAML, so the
    one error names `yaml/` and PyYAML and no failed probe. The project's `yaml/` fails at
    import, so a run that imported it would fail the probe and change the error."""
    item = f"yaml/ would replace module 'yaml' ({_hidden_description('yaml')})"
    root = _runner_project(
        tmp_path,
        monkeypatch,
        {"yaml/__init__.py": 'raise RuntimeError("the project\'s yaml/ was imported")\n'},
    )
    _assert_hidden(root, tuple(loaders.Text.imports_on_save), [item])


_ARGV_MAIN = """\
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=("repro", "run"))
if parser.parse_args().command == "run":
    import click
# A main may change its arguments; the probe keeps its own apart first.
sys.argv[1:] = []
"""


def test_the_manager_probe_runs_main_with_the_coordinators_arguments(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row P4: main parses `sys.argv` at its top level. The manager's probe gets the
    coordinator's arguments at each check: a later check in the same process with other
    arguments measures their import, and one with the first arguments again allows `click/`
    again. Each check probes every child again."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    main = tmp_path / "driver.py"
    main.write_text(_ARGV_MAIN)
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    root = _hidden_project(tmp_path, monkeypatch, _HARMLESS_SUSPECTS)
    spy = mocker.spy(loaded_source, "_probe_children")
    monkeypatch.setattr(sys, "argv", [str(main), "repro"])
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    assert _probe_reason(spy) is None, "the manager's run of main got the coordinator's arguments"
    monkeypatch.setattr(sys, "argv", [str(main), "run"])
    _assert_hidden(root, (), [item])
    assert spy.call_count == 2, "other arguments are measured by the next check's probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    monkeypatch.setattr(sys, "argv", [str(main), "repro"])
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    assert spy.call_count == 3, "the first arguments are measured again"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


def _helper_stale_helper_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, main_text: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """A project with a harmless root `click/`, run by `main.py` with `main_text` from outside
    it. Main's helper `driver/driver_helper.py`, outside every library and the project, has the
    source `import click` and bytecode of a source of the same size with the mtime put back,
    which CPython's own check accepts and runs instead. Returns the root and that bytecode
    file."""
    helper_dir = tmp_path / "driver"
    helper_dir.mkdir()
    helper = helper_dir / "driver_helper.py"
    source = "import click\n"
    # Bytecode of a source of the same size, with the mtime put back: CPython runs it.
    helper.write_text("pass".ljust(len(source) - 1) + "\n")
    py_compile.compile(str(helper), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    stale = helper.stat()
    helper.write_text(source)
    os.utime(helper, ns=(stale.st_atime_ns, stale.st_mtime_ns))
    bytecode = pathlib.Path(importlib.util.cache_from_source(str(helper)))
    assert bytecode.is_file()
    main = tmp_path / "main.py"
    main.write_text(main_text)
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.setenv("PYTHONPATH", str(helper_dir))
    monkeypatch.syspath_prepend(helper_dir)
    monkeypatch.syspath_prepend(root)
    return root, bytecode


def test_a_removed_bytecode_file_of_a_mains_helper_is_probed_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """The manager's run of main uses the helper's bytecode, which CPython's own check
    accepts though its source now imports click. Each check probes every child again: while
    that bytecode stays, the run imports no click; once it is removed, with the source
    unchanged, the source's import counts."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    root, bytecode = _helper_stale_helper_project(tmp_path, monkeypatch, "import driver_helper\n")
    spy = mocker.spy(loaded_source, "_probe_children")
    for _ in range(2):
        assert (
            loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
        ), "the accepted bytecode imports no click"
    assert spy.call_count == 2, "each check probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    bytecode.unlink()
    _assert_hidden(root, (), [item])
    assert spy.call_count == 3, "the removed bytecode is measured by the next check's probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


# Mains that change the helper's bytecode right after they import it, during the measured run.
_REMOVING_MAIN = """\
import pathlib
import driver_helper
pathlib.Path(driver_helper.__cached__).unlink(missing_ok=True)
"""
_REPLACING_MAIN = """\
import py_compile
import driver_helper
# Bytecode of the helper's own source, which imports click, for the next import.
py_compile.compile(driver_helper.__file__, cfile=driver_helper.__cached__, doraise=True)
"""


@pytest.mark.parametrize(
    "main_text",
    [
        pytest.param(_REMOVING_MAIN, id="removed"),
        pytest.param(_REPLACING_MAIN, id="replaced"),
    ],
)
def test_a_mains_helper_bytecode_changed_by_the_measured_run_is_probed_again(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    main_text: str,
) -> None:
    """The probe's run of main imports the helper's stale bytecode, which imports no
    click, then main removes or replaces that bytecode. The first check allows the root's
    `click/`: the measured run imported no click. Every later manager imports the helper's
    source, or bytecode of it, which imports click, so no names that run measured may stand
    for a later check: the second check probes every child again and refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    root, _ = _helper_stale_helper_project(tmp_path, monkeypatch, main_text)
    spy = mocker.spy(loaded_source, "_probe_children")
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    assert _probe_reason(spy) is None, "the measured run imported the stale bytecode"
    _assert_hidden(root, (), [item])
    assert spy.call_count == 2, "main's change of the bytecode is measured by the next check"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


def _helper_compile_stale(path: pathlib.Path, source: str, *, optimize: int) -> pathlib.Path:
    """Leave `path` holding `source`, with bytecode of `pass` padded to the same size and the
    mtime put back, which CPython runs in place of the source: written where `py_compile` puts
    it now, for `optimize`. Returns that bytecode file."""
    path.write_text("pass".ljust(len(source) - 1) + "\n")
    compiled = py_compile.compile(
        str(path),
        optimize=optimize,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
        doraise=True,
    )
    assert compiled is not None
    stale = path.stat()
    path.write_text(source)
    os.utime(path, ns=(stale.st_atime_ns, stale.st_mtime_ns))
    return pathlib.Path(compiled)


@pytest.mark.parametrize("late", ["optimize", "pycache-prefix"])
def test_a_main_module_runs_the_bytecode_where_its_manager_looks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture", late: str
) -> None:
    """A main run by module name runs its bytecode from where the manager looks for
    it, which a variable set after this process started moves: `PYTHONOPTIMIZE=1` to its
    `opt-1` file, `PYTHONPYCACHEPREFIX` under that prefix. That bytecode, of a source of the
    same size with the mtime put back, imports no click, though main's source does. The first
    check allows the root's `click/`; once that bytecode is removed, with the source and the
    environment unchanged, the next check refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    mains = tmp_path / "mains"
    mains.mkdir()
    main = mains / f"pivot_bytecode_main_{uuid.uuid4().hex}.py"
    prefix = tmp_path / "pycache"
    with monkeypatch.context() as compiling:
        if late == "pycache-prefix":
            # Only while `py_compile` picks the file: this process keeps its own setting.
            compiling.setattr(sys, "pycache_prefix", str(prefix))
        bytecode = _helper_compile_stale(
            main, "import click\n", optimize=1 if late == "optimize" else 0
        )
    assert bytecode.is_file()
    if late == "optimize":
        monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    else:
        monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_name": main.stem}
    )
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.syspath_prepend(mains)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(loaded_source, "_probe_children")
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "the manager runs the bytecode, which imports no click"
    assert _probe_reason(spy) is None, "no probe may fail"
    bytecode.unlink()
    _assert_hidden(root, (), [item])


def _helper_stale_main_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """`_helper_stale_helper_project` with a path main that imports its helper: the root, the
    helper's source and its bytecode file."""
    root, bytecode = _helper_stale_helper_project(tmp_path, monkeypatch, "import driver_helper\n")
    return root, tmp_path / "driver" / "driver_helper.py", bytecode


def _helper_stale_main_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """A project with a harmless root `click/`, run by a main module name from outside it.
    Main's source imports click; its bytecode, where `py_compile` puts it, is of `pass` padded
    to the same size with the mtime put back (`_helper_compile_stale`), which CPython's own
    check accepts and runs instead. Returns the root, main's source and that bytecode file."""
    mains = tmp_path / "mains"
    mains.mkdir()
    main = mains / f"pivot_touched_main_{uuid.uuid4().hex}.py"
    bytecode = _helper_compile_stale(main, "import click\n", optimize=0)
    assert bytecode.is_file()
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_name": main.stem}
    )
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.syspath_prepend(mains)
    monkeypatch.syspath_prepend(root)
    return root, main, bytecode


@pytest.mark.parametrize(
    "stale",
    [
        pytest.param(_helper_stale_main_helper, id="helper-of-main"),
        pytest.param(_helper_stale_main_module, id="main-module"),
    ],
)
def test_a_source_of_mains_run_whose_mtime_alone_moved_is_probed_again(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    stale: Callable[
        [pathlib.Path, pytest.MonkeyPatch], tuple[pathlib.Path, pathlib.Path, pathlib.Path]
    ],
) -> None:
    """The manager's run of main runs bytecode that CPython's own check accepts for a source
    that imports click: a helper's, or that of main run by module name. That bytecode imports
    no click, so the first check allows the root's `click/`. Then only the source's mtime moves
    on by a second, with no byte of the source or of its bytecode file written: CPython's check
    now refuses that bytecode, so the next manager runs the source and imports click. The next
    check probes the manager again and refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    root, source, bytecode = stale(tmp_path, monkeypatch)
    spy = mocker.spy(loaded_source, "_probe_children")
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "the accepted bytecode imports no click"
    contents = (source.read_bytes(), bytecode.read_bytes())
    status = source.stat()
    os.utime(source, ns=(status.st_atime_ns, status.st_mtime_ns + 1_000_000_000))
    assert (source.read_bytes(), bytecode.read_bytes()) == contents, "only the mtime moved"
    _assert_hidden(root, (), [item])
    assert "manager" in spy.call_args.args[0], "the manager is probed again"


# Imports click only when the data file beside it holds 1.
_SWITCHED_MAIN = """\
import pathlib

if pathlib.Path(__file__).with_name("switch.txt").read_text() == "1":
    import click
"""


def test_a_data_file_main_reads_changed_between_checks_is_probed_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Main, a script outside the project, reads a data file beside it and imports click only
    when that file holds 1. The first check, while it holds 0, allows the root's `click/`.
    Then only that file changes, to 1: main's source, its arguments, the interpreter flags, the
    environment and the path stay as they were. The next manager's run of main imports click,
    so the next check probes the manager again and refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    driver = tmp_path / "driver"
    driver.mkdir()
    switch = driver / "switch.txt"
    switch.write_text("0")
    main = driver / "main.py"
    main.write_text(_SWITCHED_MAIN)
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    spy = mocker.spy(loaded_source, "_probe_children")
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "main read 0 and imported no click"
    switch.write_text("1")
    _assert_hidden(root, (), [item])
    assert "manager" in spy.call_args.args[0], "the manager is probed again"


def test_a_worker_import_of_user_code_is_measured_at_each_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A loader module of the pipeline, outside the project and every library, holds
    `_SWITCHED_MAIN`, with its bytecode already written, as a module imported before has it.
    The worker imports it, so the worker's names depend on user code, which can read any file,
    and are not kept. The first check, while the data file holds 0, allows the root's `click/`;
    once only that file holds 1, the next check probes the worker again and refuses `click/`.
    Each check probes every child again."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    loader_dir = tmp_path / "loaders"
    loader_dir.mkdir()
    switch = loader_dir / "switch.txt"
    switch.write_text("0")
    module = f"pivot_switched_loader_{uuid.uuid4().hex}"
    source = loader_dir / f"{module}.py"
    source.write_text(_SWITCHED_MAIN)
    py_compile.compile(str(source), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    monkeypatch.setattr(loaded_source, "_main_preparation", lambda: dict[str, str]())
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.syspath_prepend(loader_dir)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(loaded_source, "_probe_children")
    assert (
        loaded_source.refuse_hidden_dependencies(root, (module,), executor_core.POOL_CHILDREN)
        is None
    ), "the worker read 0 and imported no click"
    switch.write_text("1")
    _assert_hidden(root, (module,), [item])
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


# Run by a venv's interpreter as the coordinator: two checks in one process, with an edit of an
# editable library's module between them. Pivot's imports stay under the guard, so the
# manager's run of this script imports only `pathlib` and `sys`.
_EDITED_LIBRARY_CHECK = """\
import pathlib
import sys

if __name__ == "__main__":
    from pivot import exceptions, loaded_source
    from pivot.executor import core

    root = pathlib.Path(sys.argv[1])
    module = pathlib.Path(sys.argv[2])
    # As discovery puts the project on the coordinator's path.
    sys.path.insert(0, str(root))
    loaders = (module.stem,)
    loaded_source.refuse_hidden_dependencies(root, loaders, core.POOL_CHILDREN)
    print("FIRST_CHECK_PASSED", flush=True)
    module.write_text("import colorsys\\n\\nVALUE = colorsys.rgb_to_hls(0, 0, 0)\\n")
    try:
        loaded_source.refuse_hidden_dependencies(root, loaders, core.POOL_CHILDREN)
    except exceptions.HiddenDependencyError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    print("SECOND_CHECK_PASSED")
"""


def test_an_editable_library_edited_between_two_checks_is_probed_again(
    tmp_path: pathlib.Path,
) -> None:
    """A library installed editable outside the project, as pip's `install -e git+...` puts its
    checkout in `<venv>/src` and names it in a `.pth` file of the venv's site-packages: under
    the interpreter's prefix, so its module is library code. That module is a loader module of
    the pipeline, which the worker imports. A coordinator that the venv's interpreter runs
    checks a project with a harmless root colorsys.py twice, and between the checks the module
    is edited to import colorsys. The second check probes every child again, the worker's
    import of the edited module imports colorsys, and the check refuses colorsys.py."""
    item = f"colorsys.py would replace module 'colorsys' ({_hidden_description('colorsys')})"
    venv = installed_dists.make_venv(tmp_path / "venv")
    module = f"pivot_editable_{uuid.uuid4().hex}"
    checkout = tmp_path / "venv" / "src" / module
    checkout.mkdir(parents=True)
    source = checkout / f"{module}.py"
    source.write_text("VALUE = 1\n")
    (venv.site_packages / f"{module}.pth").write_text(f"{checkout}\n")
    root = tmp_path / "project"
    root.mkdir()
    (root / "colorsys.py").write_text("VALUE = 1\n")
    script = tmp_path / "driver" / "check.py"
    script.parent.mkdir()
    script.write_text(_EDITED_LIBRARY_CHECK)
    proc = subprocess.run(
        [str(venv.python), str(script), str(root), str(source)],
        cwd=root,
        env=helpers.cli_env(tmp_path / "home", PYTHONPATH=None, PYTHONSAFEPATH=None),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert "FIRST_CHECK_PASSED" in proc.stdout, proc.stdout + proc.stderr
    assert proc.returncode == 1, proc.stdout + proc.stderr
    _assert_hidden_details(proc.stderr, [item])
    assert "SECOND_CHECK_PASSED" not in proc.stdout


def test_a_later_change_of_the_inherited_environment_is_probed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Main imports `html` only in safe-path mode. Two checks with no `PYTHONSAFEPATH` each
    probe every child. Once this process sets `PYTHONSAFEPATH=1`, its own `sys.flags`
    unchanged, the next manager inherits it and starts in safe-path mode: the next check, which
    probes every child again in that environment, refuses the root's html.py."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    main = tmp_path / "main.py"
    main.write_text("import sys\nif sys.flags.safe_path:\n    import html\n")
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    spy = mocker.spy(loaded_source, "_probe_children")
    for _ in range(2):
        assert (
            loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
        ), "a manager that starts without safe-path mode imports no html"
    assert spy.call_count == 2, "each check probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    _assert_hidden(root, (), [item])
    assert spy.call_count == 3, "the changed environment is measured by the next check"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


@final
class _LateSafePathRun:
    """`subprocess.run`, run once this process has set `PYTHONSAFEPATH=1`: the live environment
    changes after the check read it and before each probe starts."""

    def __init__(self, patched: pytest.MonkeyPatch) -> None:
        self._patched = patched
        self._run = subprocess.run
        self.started = list[None]()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._patched.setenv("PYTHONSAFEPATH", "1")
        self.started.append(None)
        return self._run(*args, **kwargs)


def test_probes_start_in_the_environment_the_check_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """The check reads the environment once, and its probes start in that one. Main
    imports `html` only in safe-path mode. This process sets `PYTHONSAFEPATH=1` only as each
    probe starts, after the check read the environment without it: the manager's probe still
    runs main outside safe-path mode, and the root's html.py is allowed, as it is again once
    the variable is gone."""
    main = tmp_path / "main.py"
    main.write_text("import sys\nif sys.flags.safe_path:\n    import html\n")
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    spy = mocker.spy(loaded_source, "_probe_children")
    with monkeypatch.context() as patched:
        late = _LateSafePathRun(patched)
        patched.setattr(subprocess, "run", late)
        assert (
            loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
        ), "the probes started in the environment the check read"
        assert late.started, "the probes started through subprocess.run"
    assert _probe_reason(spy) is None, "no probe may fail"
    assert os.environ.get("PYTHONSAFEPATH") is None, "the variable is gone again"
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None


def test_a_root_namespace_portion_joins_the_installed_namespace_in_mains_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Control for row 11: the root's `ruamel/`, with no `__init__.py`, is a portion of
    the installed `ruamel` namespace package, not a module that hides it. Main, outside the
    project, puts the root on `sys.path` and imports a helper from that portion. The manager's
    run of main finds the helper and the installed portions in one package, no probe fails, and
    the harmless calendar.py, which makes the probes run, is not refused."""
    spec = importlib.util.find_spec("ruamel")
    assert spec is not None and spec.submodule_search_locations is not None
    installed = {os.path.realpath(entry) for entry in spec.submodule_search_locations}
    assert installed, "ruamel is an installed namespace package"
    helper = f"pivot_local_{uuid.uuid4().hex}"
    observed = tmp_path / "observed"
    main = tmp_path / "main.py"
    main.write_text(
        f"""\
import sys

sys.path.insert(0, {str(tmp_path / "project")!r})
import ruamel.{helper}

with open({str(observed)!r}, "w") as observed:
    observed.write("\\n".join([ruamel.{helper}.VALUE, *ruamel.__path__]))

if __name__ == "__main__":
    raise SystemExit("the manager's run of main must not reach its guarded part")
"""
    )
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    root = _hidden_project(
        tmp_path,
        monkeypatch,
        {"calendar.py": "VALUE = 1\n", f"ruamel/{helper}.py": 'VALUE = "local"\n'},
    )
    assert root == tmp_path / "project"
    spy = mocker.spy(loaded_source, "_probe_children")
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    assert _probe_reason(spy) is None, "no probe may fail"
    value, *portions = observed.read_text().splitlines()
    assert value == "local", "main's run imported the helper from the root's portion"
    joined = {os.path.realpath(portion) for portion in portions}
    assert os.path.realpath(root / "ruamel") in joined, joined
    assert installed <= joined, f"the installed portions {installed} joined {joined}"


# Prepended to the probe program: each probe interpreter reports at a loopback barrier, which
# opens only once every probe has arrived, before it measures anything.
_PROBE_BARRIER = """\
import socket as _pivot_barrier_socket
with _pivot_barrier_socket.create_connection(("127.0.0.1", {port}), timeout=60) as _barrier:
    if _barrier.recv(1) != b"1":
        raise SystemExit("the barrier closed before every probe arrived")
del _pivot_barrier_socket, _barrier
"""


def _helper_open_barrier(server: socket.socket, parties: int, arrived: list[int]) -> None:
    """Accept `parties` probe connections, then release them all. Probes that start one after
    another never let the second arrive: the accept times out and the first probe fails."""
    connections = list[socket.socket]()
    try:
        for _ in range(parties):
            connection, _ = server.accept()
            connections.append(connection)
        arrived.append(len(connections))
        for connection in connections:
            connection.sendall(b"1")
    except TimeoutError:
        arrived.append(len(connections))
    finally:
        for connection in connections:
            connection.close()
        server.close()


def test_the_child_probes_start_together(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Rows 22 and 34: one probe per kind of child, all started before any finishes. Each waits
    at a barrier that opens only when all three have arrived."""
    root = _hidden_project(tmp_path, monkeypatch, {"html/__init__.py": "", "colorsys.py": ""})
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(60)
    port = cast("tuple[str, int]", server.getsockname())[1]
    monkeypatch.setattr(
        loaded_source,
        "_CHILD_PROBE_PROGRAM",
        _PROBE_BARRIER.format(port=port) + loaded_source._CHILD_PROBE_PROGRAM,
    )
    parties = len(executor_core.POOL_CHILDREN)
    arrived = list[int]()
    barrier = threading.Thread(target=_helper_open_barrier, args=(server, parties, arrived))
    barrier.start()
    spy = mocker.spy(loaded_source, "_probe_children")
    try:
        result = loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN)
    finally:
        barrier.join(120)
    assert not barrier.is_alive(), "the barrier never finished"
    assert arrived == [parties], f"probes at the barrier together: {arrived}"
    assert result is None
    assert _probe_reason(spy) is None, "every probe passed the barrier"


def test_a_venv_under_the_root_is_not_removed_from_the_library_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 13: yaml/ hides the PyYAML in the project's .venv, not a different installation."""
    spec = importlib.util.find_spec("yaml")
    assert spec is not None and spec.origin is not None
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": ""})
    site_packages = root / ".venv/lib/python3.13/site-packages"
    target = site_packages / "yaml"
    # A working copy, not a symlink: realpath must still name the project's venv.
    shutil.copytree(pathlib.Path(spec.origin).parent, target)
    monkeypatch.syspath_prepend(site_packages)
    monkeypatch.syspath_prepend(root)
    item = f"yaml/ would replace module 'yaml' ({os.path.realpath(target / '__init__.py')})"
    _assert_hidden(root, (), [item])


def test_names_held_by_sitecustomize_are_not_new_child_imports(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 21: the probe excludes wi_startup already held when sitecustomize finished."""
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text("import wi_startup\n")
    (startup / "wi_startup.py").write_text("VALUE = 1\n")
    root = _hidden_project(tmp_path, monkeypatch, {"wi_startup.py": "VALUE = 2\n"})
    monkeypatch.setenv("PYTHONPATH", str(startup))
    monkeypatch.syspath_prepend(startup)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(loaded_source, "_probe_children")
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    assert spy.call_count == 1


# Aliases: a top-level name of the project that is a link to the very module a child imports
# from a library. Each child's normal loaders choose its source or cached code and measure
# the dependencies imported through that link.


def _helper_pyyaml_package() -> pathlib.Path:
    """The folder of the installed PyYAML package."""
    return pathlib.Path(_hidden_description("yaml")).parent


def _helper_stdlib_copy() -> pathlib.Path:
    """The standard library's `copy.py`."""
    return pathlib.Path(_hidden_description("copy"))


def _helper_link(folder: pathlib.Path, name: str, target: pathlib.Path) -> pathlib.Path:
    """Make `folder / name` a symbolic link to `target`, and return it."""
    link = folder / name
    link.symlink_to(target, target_is_directory=target.is_dir())
    return link


def _helper_cache_path(
    source: pathlib.Path, monkeypatch: pytest.MonkeyPatch, prefix: pathlib.Path | None = None
) -> pathlib.Path:
    """The bytecode file a child reads for `source`: where this process's own settings, which
    the children inherit, put it, or under `prefix`, the `PYTHONPYCACHEPREFIX` the children
    start with."""
    with monkeypatch.context() as cached:
        if prefix is not None:
            cached.setattr(sys, "pycache_prefix", str(prefix))
        return pathlib.Path(importlib.util.cache_from_source(str(source)))


def _helper_compile_other_code(
    source: pathlib.Path, cfile: pathlib.Path, scratch: pathlib.Path
) -> None:
    """Write `cfile`, bytecode that CPython's own check accepts for `source` and that holds
    other code: compiled from `pass` padded to `source`'s size, in a file of `scratch` given
    `source`'s mtime, as `_helper_compile_stale` makes it without writing `source`, which links
    to a library's file."""
    status = source.stat()
    scratch.mkdir(exist_ok=True)
    other = scratch / source.name
    other.write_text("pass".ljust(status.st_size - 1) + "\n")
    os.utime(other, ns=(status.st_atime_ns, status.st_mtime_ns))
    py_compile.compile(
        str(other),
        cfile=str(cfile),
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
        doraise=True,
    )


_CACHED_HTML_IMPORT = 'import html\nhtml.escape("<cached>")\n'


def _helper_compile_alias_code(
    source: pathlib.Path, cfile: pathlib.Path, scratch: pathlib.Path, appended_code: str
) -> None:
    """Give a test-owned alias timestamp-valid cached code with an explicit appended payload."""
    original = source.read_text()
    extra = "\n" + appended_code
    source.write_text(original + "\n#" + " " * (len(extra) - 3) + "\n")
    scratch.mkdir(exist_ok=True)
    other = scratch / source.name
    other.write_text(original + extra)
    status = source.stat()
    assert other.stat().st_size == status.st_size
    os.utime(other, ns=(status.st_atime_ns, status.st_mtime_ns))
    py_compile.compile(
        str(other),
        cfile=str(cfile),
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
        doraise=True,
    )


def _helper_copy_module(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Copy stdlib copy.py into a test-owned path entry so its source may be changed safely."""
    site = tmp_path / "site"
    site.mkdir()
    module = site / "copy.py"
    shutil.copyfile(_helper_stdlib_copy(), module)
    monkeypatch.syspath_prepend(site)
    return module


def _helper_pyyaml_copy(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A copy of the installed PyYAML package, without its bytecode, in a path entry of this
    test's own ahead of the installed one, as a `--target` install is: the PyYAML each child
    imports, which the test may change without changing the installation other tests share.
    Returns the copy's package folder."""
    site = tmp_path / "site"
    package = site / "yaml"
    shutil.copytree(_helper_pyyaml_package(), package, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.syspath_prepend(site)
    return package


@pytest.mark.parametrize(
    ("name", "target"),
    [
        pytest.param("yaml", _helper_pyyaml_package, id="row-P5-package"),
        pytest.param("copy.py", _helper_stdlib_copy, id="row-P6-module"),
    ],
)
def test_a_link_to_the_library_module_a_child_imports_is_allowed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    name: str,
    target: Callable[[], pathlib.Path],
) -> None:
    """Rows P5 and P6: the root's `yaml/` is a link to the installed PyYAML package, or its
    `copy.py` a link to the standard library's `copy.py`. A child imports that name, so the
    check probes. The link is the same import target as the library, and its normal imports
    hide no other dependency, so nothing is refused."""
    linked = target()
    root = _hidden_project(tmp_path, monkeypatch, {})
    _helper_link(root, name, linked)
    spy = mocker.spy(loaded_source, "_probe_children")
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    assert spy.call_count == 1, "the link is a suspect, so the check probes"


_FILE_CONTEXT_ALIAS = """\
import pathlib

if pathlib.Path(__file__).with_suffix(".flag").exists():
    import html

    html.escape("<alias>")
"""


_CACHED_FILE_ALIAS = """\
import pathlib

if pathlib.Path(__cached__).exists():
    import html

    html.escape("<cached>")
"""


def _helper_file_context_alias_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """Link a library helper into a project whose html.py must stay unused unless imported."""
    library = tmp_path / "site"
    library.mkdir()
    source = library / "probe_dep.py"
    source.write_text(_FILE_CONTEXT_ALIAS)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    _helper_link(root, "probe_dep.py", source)
    monkeypatch.syspath_prepend(library)
    monkeypatch.syspath_prepend(root)
    main = tmp_path / "driver.py"
    main.write_text("import probe_dep\n")
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    return root


def test_an_alias_import_uses_the_alias_file_context(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Equal code can import another dependency only when run through its project alias."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    root = _helper_file_context_alias_project(tmp_path, monkeypatch)
    (root / "probe_dep.flag").touch()
    spy = mocker.spy(loaded_source, "_probe_children")

    _assert_hidden(root, (), [item])

    assert spy.call_count == 1, "the refusal comes from one set of child probes"
    assert _probe_reason(spy) is None, "the dependency is measured, not a failed-probe fallback"


def test_an_alias_without_the_context_that_imports_a_dependency_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """The same alias is harmless when neither location has the flag that imports html."""
    root = _helper_file_context_alias_project(tmp_path, monkeypatch)
    spy = mocker.spy(loaded_source, "_probe_children")

    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None

    assert spy.call_count == 1, "the alias is checked rather than ignored"
    assert _probe_reason(spy) is None, "no probe may fail"


def test_an_alias_cache_file_created_by_import_selects_a_measured_dependency(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Normal imports create bytecode before module code checks whether its cache file exists."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.setattr(sys, "pycache_prefix", None)
    library = tmp_path / "site"
    library.mkdir()
    source = library / "probe_dep.py"
    source.write_text(_CACHED_FILE_ALIAS)
    imported = _import_before_recorder(source, monkeypatch)
    assert pathlib.Path(imported.__cached__).is_file(), "the coordinator imports the library first"
    monkeypatch.syspath_prepend(library)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    link = _helper_link(root, "probe_dep.py", source)
    assert not _helper_cache_path(link, monkeypatch).exists(), "the alias has not been imported"
    # The worker launcher passes no interpreter flags, so even a pytest started with -B gives
    # this child normal bytecode writes once PYTHONDONTWRITEBYTECODE is removed.
    children = {"worker": executor_core.CHILD_MODULES["worker"]}
    spy = mocker.spy(loaded_source, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        loaded_source.refuse_hidden_dependencies(root, ("probe_dep",), children)

    _assert_hidden_details(str(caught.value), [item])
    assert spy.call_count == 1, "the dependency is measured in the worker's import phase"
    assert _probe_reason(spy) is None, "the refusal must not come from an import failure"


def test_a_root_alias_is_not_used_by_a_start_only_child_running_from_a_subfolder(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A startup import uses the library when the root alias is only on the later worker path."""
    library = tmp_path / "site"
    library.mkdir()
    source = library / "probe_dep.py"
    source.write_text(_FILE_CONTEXT_ALIAS)
    monkeypatch.syspath_prepend(library)
    root = _hidden_project(
        tmp_path, monkeypatch, {"probe_dep.flag": "", "sub/html.py": ""}, cwd="sub"
    )
    _helper_link(root, "probe_dep.py", source)
    monkeypatch.setenv("PYTHONPATH", str(library))
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    child = loaded_source.ChildModules(
        start=("probe_dep",),
        other=(),
        environment=loaded_source.ChildEnvironment.NATIVE,
        launcher_flags=True,
    )
    spy = mocker.spy(loaded_source, "_probe_children")

    assert loaded_source.refuse_hidden_dependencies(root, (), {"trackers": child}) is None

    assert spy.call_count == 1, "the startup import is measured rather than skipped"
    assert _probe_reason(spy) is None, "no probe may fail"


def test_a_workers_later_import_uses_a_root_alias_absent_from_its_startup_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Only the worker's later path reaches the alias whose local flag selects an html import."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    library = tmp_path / "site"
    library.mkdir()
    source = library / "probe_dep.py"
    source.write_text(_FILE_CONTEXT_ALIAS)
    monkeypatch.syspath_prepend(library)
    root = _hidden_project(tmp_path, monkeypatch, {"probe_dep.flag": "", "html.py": ""}, cwd="sub")
    _helper_link(root, "probe_dep.py", source)
    monkeypatch.setenv("PYTHONPATH", str(library))
    child = loaded_source.ChildModules(
        start=("argparse",),
        other=("probe_dep",),
        environment=loaded_source.ChildEnvironment.PYTHON,
    )
    spy = mocker.spy(loaded_source, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        loaded_source.refuse_hidden_dependencies(root, (), {"worker": child})

    _assert_hidden_details(str(caught.value), [item])
    assert spy.call_count == 1, "only the worker's imports are measured"
    assert _probe_reason(spy) is None, "the alias's import is measured, not a failed probe"


_TRACKER_START_IMPORT_CONTROL = """\
import sys

assert not sys.flags.safe_path
assert not sys.flags.ignore_environment
for name in sys.argv[2:]:
    __import__(name)
import random

assert random.__file__ == sys.argv[1], (sys.argv[1], random.__file__)
assert random.__spec__ is not None
assert random.__spec__.origin == sys.argv[1], random.__spec__
assert isinstance(random.Random(0), random.Random)
print("RANDOM_ORIGIN=" + random.__file__)
print("TRACKER_IMPORTS_PASSED")
"""


def _helper_assert_tracker_startup_winner(
    root: pathlib.Path,
    home: pathlib.Path,
    expected_origin: pathlib.Path,
    library: pathlib.Path,
    mocker: "MockerFixture",
) -> None:
    """Check the ordinary tracker's winning module before requiring admission to allow it."""
    child = executor_core.TRACKER_CHILDREN["trackers"]
    control = helpers.run_cli(
        root / "sub",
        home,
        sys.executable,
        "-c",
        _TRACKER_START_IMPORT_CONTROL,
        str(expected_origin),
        *child.start,
    )
    assert control.returncode == 0, (
        "fixture invalid: ordinary tracker-module imports must use the expected random module:\n"
        + control.stdout
        + control.stderr
    )
    assert f"RANDOM_ORIGIN={expected_origin}\n" in control.stdout, control.stdout
    assert "TRACKER_IMPORTS_PASSED" in control.stdout, control.stdout
    assert expected_origin.resolve() == library.resolve()
    assert not (sys.flags.safe_path or sys.flags.ignore_environment), (
        "fixture invalid: the tracker launcher must inherit ordinary coordinator path flags"
    )
    spy = mocker.spy(loaded_source, "_probe_children")

    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.TRACKER_CHILDREN) is None
    )

    assert spy.call_count == 1, "the actual tracker child is probed"
    assert set(spy.call_args.args[0]) == set(executor_core.TRACKER_CHILDREN)
    assert _probe_reason(spy) is None, "the tracker probe imports successfully"


def test_a_tracker_startup_alias_precedes_a_conflicting_root_on_pythonpath(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A cwd alias selected before PYTHONPATH's root module leaves the tracker's imports working."""
    linked = pathlib.Path(_hidden_description("random"))
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""}, cwd="sub")
    alias = _helper_link(root / "sub", "random.py", linked)
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)

    _helper_assert_tracker_startup_winner(root, tmp_path / "home", alias, linked, mocker)


def test_a_tracker_startup_library_precedes_a_conflicting_root_on_pythonpath(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """An ordinary stdlib entry before the conflicting root keeps tracker imports working."""
    linked = pathlib.Path(_hidden_description("random"))
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""}, cwd="sub")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(linked.parent), str(root))))
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)

    _helper_assert_tracker_startup_winner(root, tmp_path / "home", linked, linked, mocker)


_ROOT_RANDOM_IMPORT_CONTROL = """\
import sys
assert not sys.flags.safe_path
assert not sys.flags.ignore_environment
import random
assert random.__file__ == sys.argv[1], (sys.argv[1], random.__file__)
assert random.__spec__ is not None
assert random.__spec__.origin == sys.argv[1], random.__spec__
print('RANDOM_ORIGIN=' + random.__file__)
"""


def test_a_tracker_startup_root_winner_is_refused_without_a_cwd_alias(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Without an earlier cwd alias, PYTHONPATH's root random module really wins and is refused."""
    library = _hidden_description("random")
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""}, cwd="sub")
    candidate = root / "random.py"
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    control = helpers.run_cli(
        root / "sub",
        tmp_path / "home",
        sys.executable,
        "-c",
        _ROOT_RANDOM_IMPORT_CONTROL,
        str(candidate),
    )
    assert control.returncode == 0, (
        "fixture invalid: an ordinary interpreter must select the root random module:\n"
        + control.stdout
        + control.stderr
    )
    assert f"RANDOM_ORIGIN={candidate}\n" in control.stdout, control.stdout
    assert not (sys.flags.safe_path or sys.flags.ignore_environment), (
        "fixture invalid: the tracker launcher must inherit ordinary coordinator path flags"
    )
    spy = mocker.spy(loaded_source, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.TRACKER_CHILDREN)

    _assert_hidden_details(
        str(caught.value), [f"random.py would replace module 'random' ({library})"]
    )
    assert spy.call_count == 1, "the actual tracker child is probed"
    assert set(spy.call_args.args[0]) == set(executor_core.TRACKER_CHILDREN)
    assert _probe_reason(spy) is None, "the real winner is measured, not a failed-probe fallback"


# A worker's loader module outside the project that loads `probe_shared` from one file by its
# location, as a plugin loader does: no finder of `sys.meta_path` is asked for the name.
_EXPLICIT_LOADER = """\
import importlib.util
import sys

_spec = importlib.util.spec_from_file_location("probe_shared", {target!r})
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
sys.modules["probe_shared"] = _module
_spec.loader.exec_module(_module)
"""
# Imports the loader module with the worker path's order (the root, then the library) and shows
# which file it loaded and that no finder was asked for `probe_shared`.
_EXPLICIT_LOAD_CONTROL = """\
import sys


class Asked:
    names = []

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        cls.names.append(name)
        return None


sys.path[:0] = sys.argv[1:3]
sys.meta_path.insert(0, Asked)
import probe_loader

module = sys.modules["probe_shared"]
assert "probe_shared" not in Asked.names, Asked.names
assert module.__file__ == sys.argv[3], (sys.argv[3], module.__file__)
assert module.__spec__.origin == sys.argv[3], module.__spec__
assert module.VALUE == sys.argv[4], module.VALUE
print("EXPLICIT_ORIGIN=" + module.__spec__.origin)
print("SEARCH_LOCATIONS=" + repr(module.__spec__.submodule_search_locations))
"""
# As six does for its own importer, a plain module file marks its loaded spec as a package's
# while it runs. Its file is still the module's own file.
_SIX_STYLE_SEARCH_LOCATIONS = "__spec__.submodule_search_locations = []\n"


def _helper_explicit_loader_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    selected_folder: str,
    project_tail: str = "",
    search_locations: str = "None",
) -> tuple[pathlib.Path, pathlib.Path]:
    """A root `probe_shared.py` and a library one, each holding its folder's name, and a library
    loader module that loads the one in `selected_folder` directly; the root module then runs
    `project_tail`. A plain interpreter shows the loaded file and its spec's search locations
    (`search_locations`, as `repr` gives them) before any check. Returns the root and the
    library folder."""
    library = tmp_path / "library"
    library.mkdir()
    (library / "probe_shared.py").write_text("VALUE = 'library'\n")
    monkeypatch.syspath_prepend(library)
    root = _hidden_project(
        tmp_path, monkeypatch, {"probe_shared.py": "VALUE = 'project'\n" + project_tail}
    )
    selected = tmp_path / selected_folder / "probe_shared.py"
    (library / "probe_loader.py").write_text(_EXPLICIT_LOADER.format(target=str(selected)))
    control = helpers.run_cli(
        root,
        tmp_path / "home",
        sys.executable,
        "-c",
        _EXPLICIT_LOAD_CONTROL,
        str(root),
        str(library),
        str(selected),
        selected_folder,
    )
    assert control.returncode == 0, (
        "fixture invalid: the loader module must load the selected file past every finder:\n"
        + control.stdout
        + control.stderr
    )
    assert f"EXPLICIT_ORIGIN={selected}\n" in control.stdout, control.stdout
    assert f"SEARCH_LOCATIONS={search_locations}\n" in control.stdout, control.stdout
    return root, library


@pytest.mark.parametrize(
    ("project_tail", "search_locations"),
    [
        pytest.param("", "None", id="plain-module"),
        pytest.param(_SIX_STYLE_SEARCH_LOCATIONS, "[]", id="marks-spec-as-package"),
    ],
)
def test_a_worker_loader_that_loads_the_root_module_by_its_file_is_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    project_tail: str,
    search_locations: str,
) -> None:
    """A worker's loader module loads the root's `probe_shared.py` by its file location, which
    no finder sees. The module keeps the spec its loader used, so the root file is refused, also
    when the module marks its spec as a package's (search locations `[]`, as six does): its file
    is still the root's module file."""
    root, library = _helper_explicit_loader_project(
        tmp_path, monkeypatch, "project", project_tail, search_locations
    )
    shown = os.path.realpath(library / "probe_shared.py")
    spy = mocker.spy(loaded_source, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        loaded_source.refuse_hidden_dependencies(
            root, ("probe_loader",), {"worker": executor_core.CHILD_MODULES["worker"]}
        )

    _assert_hidden_details(
        str(caught.value), [f"probe_shared.py would replace module 'probe_shared' ({shown})"]
    )
    assert spy.call_count == 1, "the worker is probed"
    assert _probe_reason(spy) is None, "the loaded file is measured, not a failed-probe fallback"


def test_a_worker_loader_that_loads_the_library_module_by_its_file_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """The same loader module loading the library's `probe_shared.py` leaves the root's file
    unused: a module no finder saw is not refused for its name alone."""
    root, _ = _helper_explicit_loader_project(tmp_path, monkeypatch, "library")
    spy = mocker.spy(loaded_source, "_probe_children")

    assert (
        loaded_source.refuse_hidden_dependencies(
            root, ("probe_loader",), {"worker": executor_core.CHILD_MODULES["worker"]}
        )
        is None
    )

    assert spy.call_count == 1, "the worker is probed"
    assert _probe_reason(spy) is None, "no probe may fail"


def test_a_plain_module_alias_with_a_synthetic_dotted_module_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """six.moves comes from six's importer, not a package directory beside its module alias."""
    linked = pathlib.Path(_hidden_description("six"))
    root = _hidden_project(tmp_path, monkeypatch, {})
    _helper_link(root, "six.py", linked)
    main = tmp_path / "driver.py"
    main.write_text("import six.moves\n")
    monkeypatch.setattr(
        loaded_source, "_main_preparation", lambda: {"init_main_from_path": str(main)}
    )
    spy = mocker.spy(loaded_source, "_probe_children")

    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None

    assert spy.call_count == 1, "the alias is checked rather than ignored"
    assert _probe_reason(spy) is None, "no probe may fail"


def _helper_link_pyyaml_init_as_a_module(root: pathlib.Path) -> None:
    _helper_link(root, "yaml.py", _helper_pyyaml_package() / "__init__.py")


def _helper_package_linking_pyyaml_init(root: pathlib.Path) -> None:
    (root / "yaml").mkdir()
    _helper_link(root / "yaml", "__init__.py", _helper_pyyaml_package() / "__init__.py")


def _helper_link_copy_as_an_extension(root: pathlib.Path) -> None:
    _helper_link(root, _HIDDEN_EXTENSION, _helper_stdlib_copy())


@pytest.mark.parametrize(
    ("entry", "module", "setup"),
    [
        pytest.param(
            "yaml.py", "yaml", _helper_link_pyyaml_init_as_a_module, id="row-P7-module-for-package"
        ),
        pytest.param(
            "yaml/", "yaml", _helper_package_linking_pyyaml_init, id="row-P8-another-folder"
        ),
        pytest.param(
            _HIDDEN_EXTENSION,
            "copy",
            _helper_link_copy_as_an_extension,
            id="row-P11-another-loader",
        ),
    ],
)
def test_a_link_to_another_import_target_is_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    module: str,
    setup: Callable[[pathlib.Path], None],
) -> None:
    """Rows P7, P8 and P11: a link whose file resolves to the library's file but whose spec is
    another import target is refused, as any module that hides the library's is: `yaml.py`, a
    module, linked to PyYAML's `__init__.py`; a `yaml/` package whose `__init__.py` links there
    but whose folder is not PyYAML's, so its submodules are not PyYAML's; `copy` with an
    extension suffix, linked to the standard library's `copy.py`, which the extension loader
    would load."""
    item = f"{entry} would replace module '{module}' ({_hidden_description(module)})"
    root = _hidden_project(tmp_path, monkeypatch, {})
    setup(root)
    _assert_hidden(root, (), [item])


def test_a_link_runs_selected_bytecode_that_imports_a_hidden_dependency(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Accepted alias bytecode imports html while the library source does not."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    linked = _helper_copy_module(tmp_path, monkeypatch)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    link = _helper_link(root, "copy.py", linked)
    _helper_compile_alias_code(
        link,
        _helper_cache_path(link, monkeypatch),
        tmp_path / "scratch",
        _CACHED_HTML_IMPORT,
    )
    spy = mocker.spy(loaded_source, "_probe_children")

    _assert_hidden(root, (), [item])

    assert spy.call_count == 1
    assert _probe_reason(spy) is None, "the selected cache's import is measured, not a failed probe"


def test_an_alias_with_api_compatible_but_different_bytecode_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Different accepted alias bytecode is allowed when its imports hide no dependency."""
    source = _helper_copy_module(tmp_path, monkeypatch)
    marker = "ALIAS_BYTECODE_MARKER = True\n"
    root = _hidden_project(tmp_path, monkeypatch, {})
    link = _helper_link(root, "copy.py", source)
    _helper_compile_alias_code(
        link, _helper_cache_path(link, monkeypatch), tmp_path / "scratch", marker
    )
    alias = _import_before_recorder(link, monkeypatch)
    assert alias.ALIAS_BYTECODE_MARKER is True, "Python must accept the alias's different bytecode"
    value = [[1]]
    assert alias.copy(value)[0] is value[0]
    copied = alias.deepcopy(value)
    assert copied == value
    assert copied[0] is not value[0]
    spy = mocker.spy(loaded_source, "_probe_children")

    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None

    assert spy.call_count == 1, "the alias's imports are checked"
    assert _probe_reason(spy) is None, "no probe may fail"


def test_a_link_beside_the_bytecode_its_child_wrote_is_allowed_at_the_next_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normal alias imports create their cache, and the next check can use that cache."""
    linked = _helper_stdlib_copy()
    root = _hidden_project(tmp_path, monkeypatch, {})
    link = _helper_link(root, "copy.py", linked)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    assert not _helper_cache_path(link, monkeypatch).exists(), "the alias cache starts absent"
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "the first run"
    assert _helper_cache_path(link, monkeypatch).is_file()
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "the second run reads the bytecode its child wrote"


def test_selected_alias_bytecode_under_a_prefix_imports_a_hidden_dependency(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """An alias's initializer cache under a prefix can add an import absent from its source."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    prefix = tmp_path / "pycache"
    linked = _helper_pyyaml_copy(tmp_path, monkeypatch)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    init = _helper_link(root, "yaml", linked) / "__init__.py"
    _helper_compile_alias_code(
        init,
        _helper_cache_path(init, monkeypatch, prefix),
        tmp_path / "scratch",
        _CACHED_HTML_IMPORT,
    )
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    spy = mocker.spy(loaded_source, "_probe_children")

    _assert_hidden(root, (), [item])

    assert spy.call_count == 1
    assert _probe_reason(spy) is None, "the initializer's cached import is measured"


def test_selected_alias_submodule_bytecode_under_a_prefix_imports_a_hidden_dependency(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """An imported alias submodule's cache can add an import absent from its source."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    prefix = tmp_path / "pycache"
    linked = _helper_pyyaml_copy(tmp_path, monkeypatch)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    submodule = _helper_link(root, "yaml", linked) / "loader.py"
    _helper_compile_alias_code(
        submodule,
        _helper_cache_path(submodule, monkeypatch, prefix),
        tmp_path / "scratch",
        _CACHED_HTML_IMPORT,
    )
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    spy = mocker.spy(loaded_source, "_probe_children")

    _assert_hidden(root, (), [item])

    assert spy.call_count == 1
    assert _probe_reason(spy) is None, "the used submodule's cached import is measured"


def test_a_link_under_a_prefix_is_allowed_at_the_next_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P13: P5's project under `PYTHONPYCACHEPREFIX`, checked twice. Between the checks,
    the first run's children import PyYAML through the link and write its bytecode under the
    prefix at the link's paths, from the same sources, as `py_compile` does here. The second
    check imports the link normally and allows it."""
    prefix = tmp_path / "pycache"
    linked = _helper_pyyaml_package()
    root = _hidden_project(tmp_path, monkeypatch, {})
    link = _helper_link(root, "yaml", linked)
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "the first run"
    for source in sorted(link.glob("*.py")):
        py_compile.compile(
            str(source),
            cfile=str(_helper_cache_path(source, monkeypatch, prefix)),
            invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
            doraise=True,
        )
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "the second run reads the bytecode its children wrote"


def test_other_code_at_the_cache_path_of_a_submodule_no_child_imports_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P14: P5's project under `PYTHONPYCACHEPREFIX`, linked to a copy of PyYAML that also
    holds `pivot_unused.py`, a submodule that no child imports. At the link's path for that
    submodule lies bytecode that CPython accepts for its file and that holds other code.
    No child imports that submodule, so the link is allowed."""
    prefix = tmp_path / "pycache"
    root = _hidden_project(tmp_path, monkeypatch, {})
    package = _helper_pyyaml_copy(tmp_path, monkeypatch)
    monkeypatch.syspath_prepend(root)
    (package / "pivot_unused.py").write_text("VALUE = 1\n")
    unused = _helper_link(root, "yaml", package) / "pivot_unused.py"
    _helper_compile_other_code(
        unused, _helper_cache_path(unused, monkeypatch, prefix), tmp_path / "scratch"
    )
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None


def test_a_link_to_a_library_compiled_without_debug_ranges_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P15: P5's project with no cache prefix, linked to a copy of PyYAML that
    `python -X no_debug_ranges -m compileall` compiled: the link and the library read the same
    bytecode files, so the link is allowed."""
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    root = _hidden_project(tmp_path, monkeypatch, {})
    package = _helper_pyyaml_copy(tmp_path, monkeypatch)
    monkeypatch.syspath_prepend(root)
    compiled = subprocess.run(
        [sys.executable, "-X", "no_debug_ranges", "-m", "compileall", "-q", str(package)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    _helper_link(root, "yaml", package)
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None


def test_a_link_checked_without_debug_ranges_and_then_with_them_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P16: P6's project, checked once with `PYTHONNODEBUGRANGES=1` and then without it.
    Between the checks, a child of the first run writes the bytecode file beside the link with
    no debug ranges, as `python -m py_compile` does here under that variable. Python can
    reuse that cache under the next check's flags, so the second check allows the link."""
    linked = _helper_stdlib_copy()
    root = _hidden_project(tmp_path, monkeypatch, {})
    link = _helper_link(root, "copy.py", linked)
    monkeypatch.setenv("PYTHONNODEBUGRANGES", "1")
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "the first run"
    compiled = subprocess.run(
        [sys.executable, "-m", "py_compile", str(link)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    assert _helper_cache_path(link, monkeypatch).is_file()
    monkeypatch.delenv("PYTHONNODEBUGRANGES")
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "the second run reads the bytecode its child wrote"


def test_a_link_to_pyyaml_with_its_extension_module_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P17: P5's project, where the installed PyYAML holds its extension `yaml._yaml`,
    which `yaml/__init__.py` imports through `yaml.cyaml`. Normal extension loading through
    the package alias is allowed."""
    extension = importlib.util.find_spec("yaml._yaml")
    assert extension is not None, "the installed PyYAML holds its extension"
    assert isinstance(extension.loader, importlib.machinery.ExtensionFileLoader), extension
    assert getattr(importlib.import_module("yaml"), "__with_libyaml__", False), (
        "yaml.cyaml imports the extension"
    )
    linked = _helper_pyyaml_package()
    root = _hidden_project(tmp_path, monkeypatch, {})
    _helper_link(root, "yaml", linked)
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None


def test_a_link_added_between_two_checks_is_judged_with_every_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row P18: the first check of a project with a harmless root colorsys.py probes every
    child; then the root gains `yaml/`, a link to the installed PyYAML package, as between two
    runs of a watch session. The second check probes every child again and allows the link."""
    linked = _helper_pyyaml_package()
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": ""})
    spy = mocker.spy(loaded_source, "_probe_children")
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    _helper_link(root, "yaml", linked)
    assert (
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    ), "the link is judged at the second check"
    assert [set(call.args[0]) for call in spy.call_args_list] == [
        set(executor_core.POOL_CHILDREN),
        set(executor_core.POOL_CHILDREN),
    ]


def test_alias_bytecode_added_after_a_check_imports_a_hidden_dependency_at_the_next_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A later check measures the new dependency imported by a newly selected alias cache."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    linked = _helper_copy_module(tmp_path, monkeypatch)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    link = _helper_link(root, "copy.py", linked)
    spy = mocker.spy(loaded_source, "_probe_children")
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    _helper_compile_alias_code(
        link,
        _helper_cache_path(link, monkeypatch),
        tmp_path / "scratch",
        _CACHED_HTML_IMPORT,
    )
    _assert_hidden(root, (), [item])
    assert [set(call.args[0]) for call in spy.call_args_list] == [
        set(executor_core.POOL_CHILDREN),
        set(executor_core.POOL_CHILDREN),
    ]
    assert _probe_reason(spy) is None, "the later check measures the selected cache's import"


async def _hidden_engine(_ready: object) -> None:
    raise AssertionError("the engine must not run")


def test_tui_refuses_before_it_starts_resource_trackers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 28: a cwd random.py names the hidden dependency before resource trackers start."""
    item = f"random.py would replace module 'random' ({_hidden_description('random')})"
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""})
    monkeypatch.setattr(discovery, "import_session_root", lambda: root)
    trackers = mocker.patch.object(
        executor_core,
        "start_resource_trackers",
        autospec=True,
        side_effect=AssertionError("trackers started before refusal"),
    )
    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        _run_common.run_tui_with_engine(object(), _hidden_engine, root / "agent.sock")
    _assert_hidden_details(str(caught.value), [item])
    trackers.assert_not_called()


def test_tui_checks_only_tracker_imports_before_an_up_to_date_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 29: yaml/ passes the TUI's tracker-only check and reaches tracker startup."""
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": ""})
    monkeypatch.setattr(discovery, "import_session_root", lambda: root)
    trackers = mocker.patch.object(
        executor_core,
        "start_resource_trackers",
        autospec=True,
        side_effect=RuntimeError("tracker startup reached"),
    )
    with pytest.raises(RuntimeError, match="^tracker startup reached$"):
        _run_common.run_tui_with_engine(object(), _hidden_engine, root / "agent.sock")
    trackers.assert_called_once_with()


def test_without_an_import_session_the_cwd_is_checked_on_its_own_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 30: cwd random is refused; cwd yaml is allowed when cwd is absent from worker_path."""
    origin = _hidden_description("random")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(
        sys, "path", [entry for entry in sys.path if entry and os.path.realpath(entry) != str(cwd)]
    )
    candidate = cwd / "random.py"
    candidate.write_text("")
    _assert_hidden(None, (), [f"{candidate} would replace module 'random' ({origin})"])
    candidate.unlink()
    (cwd / "yaml").mkdir()
    (cwd / "yaml/__init__.py").write_text("")
    assert loaded_source.refuse_hidden_dependencies(None, (), executor_core.POOL_CHILDREN) is None


@pytest.mark.parametrize(
    ("program", "reason_text"),
    [
        pytest.param(
            "import sys; sys.stdin.read(); print('probe deliberate failure', file=sys.stderr); sys.exit(1)",
            "probe deliberate failure",
            id="exit",
        ),
        pytest.param("import sys, time; sys.stdin.read(); time.sleep(60)", None, id="timeout"),
        pytest.param(
            "import os, sys; sys.stdin.read(); os.write(int(sys.argv[1]), b'malformed report')",
            "report",
            id="unreadable",
        ),
    ],
)
def test_a_failed_child_probe_refuses_every_suspect(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    program: str,
    reason_text: str | None,
) -> None:
    """Row 31: exit, timeout and a malformed report refuse every suspect, not just child imports."""
    items = [
        f"{shown} would replace module '{name}' ({_hidden_description(name)})"
        for shown, name in (("html/", "html"), ("yaml/", "yaml"))
    ]
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": "", "html/__init__.py": ""})
    monkeypatch.setattr(loaded_source, "_CHILD_PROBE_PROGRAM", program)
    monkeypatch.setattr(loaded_source, "_CONFIRM_TIMEOUT_S", 1)
    spy = mocker.spy(loaded_source, "_probe_children")
    started = time.monotonic()
    for _ in range(2):
        with pytest.raises(exceptions.HiddenDependencyError) as caught:
            loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN)
        result = cast("tuple[dict[str, object], str | None]", spy.spy_return)
        assert result[0] == {}
        reason = result[1]
        assert reason is not None and reason.strip()
        if reason_text is not None:
            assert reason_text in reason, reason
        else:
            assert any(
                word in reason.lower()
                for word in ("timeout", "timed out", "deadline", "time limit")
            ), reason
        _assert_hidden_details(str(caught.value), items, reason)
    assert spy.call_count == 2, "a failed probe must not be cached"
    assert time.monotonic() - started < 15, "the one-second probe deadline was not enforced"


@final
class _ReusedPosix:
    """`importlib.util.module_from_spec`, except that a spec of the built-in `posix` module gets
    back the instance `sys.modules` already holds: no new instance starts, so nothing reads the
    C environment again."""

    def __init__(self) -> None:
        self._module_from_spec = importlib.util.module_from_spec

    def __call__(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        if spec.name == "posix":
            return sys.modules["posix"]
        return self._module_from_spec(spec)


def test_a_failed_read_of_the_c_environment_refuses_every_suspect(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 39: the manager's and the trackers' checks read the C environment through a new
    instance of the built-in `posix` module. Here that read fails: `module_from_spec` gives back
    the instance `sys.modules` holds, whose mapping is no new read. The check refuses every
    suspect, row 1's `yaml/` and the harmless colorsys.py alike, names the failed read, and
    shows no value of the environment."""
    items = [
        f"{shown} would replace module '{name}' ({_hidden_description(name)})"
        for shown, name in (("colorsys.py", "colorsys"), ("yaml/", "yaml"))
    ]
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": "", "colorsys.py": ""})
    sentinel = "native-environment-sentinel"
    monkeypatch.setenv("PIVOT_NATIVE_ENV_SENTINEL", sentinel)
    monkeypatch.setattr(importlib.util, "module_from_spec", _ReusedPosix())
    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN)
    message = str(caught.value)
    assert message.count(" would replace module ") == len(items), message
    assert [message.count(item) for item in items] == [1] * len(items), message
    assert message.count("Rename each of these files or folders.") == 1, message
    assert "child process" in message.lower(), message
    assert "could not" in message.lower(), message
    assert "environment" in message.lower(), "the error names the failed read of the environment"
    assert sentinel not in message, "the error shows no value of the environment"


_PIVOT_PYPROJECT = pathlib.Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_the_c_environment_reader_is_pinned_to_the_python_pivot_supports() -> None:
    """Row 40: the reader of the C environment relies on CPython 3.13's built-in `posix` module.
    `requires-python` in Pivot's own `pyproject.toml` must admit Python 3.13 and no other
    Python, so the reader is ported before Pivot supports another version."""
    requirement = tomllib.loads(_PIVOT_PYPROJECT.read_text("utf-8"))["project"]["requires-python"]
    supported = specifiers.SpecifierSet(requirement)
    candidates = [
        version.Version(f"{major}.{minor}.{micro}{suffix}")
        for major in (2, 3, 4)
        for minor in range(40)
        for micro in (0, 1, 99)
        for suffix in ("", "a1", "rc1")
    ]
    # Pre-releases count: a requirement that admits 3.14's betas already admits another Python.
    admitted = [
        candidate for candidate in candidates if supported.contains(candidate, prereleases=True)
    ]
    assert any(candidate.release[:2] == (3, 13) for candidate in admitted), (
        f"requires-python {requirement!r} admits no Python 3.13"
    )
    others = sorted({str(candidate) for candidate in admitted if candidate.release[:2] != (3, 13)})
    assert others == [], f"requires-python {requirement!r} admits Pythons other than 3.13"


_UNGUARDED_PIVOT = """\
import os
import pathlib
import sys
import unittest.mock
from pivot import exceptions, loaded_source
from pivot.executor import core

root = pathlib.Path(ROOT)
markers = pathlib.Path(MARKERS)
original = loaded_source._probe_children

def record(*args, **kwargs):
    (markers / str(os.getpid())).write_text("probe")
    if len(list(markers.iterdir())) > 1:
        raise AssertionError("a second set of probes started while bootstrapping")
    result = original(*args, **kwargs)
    (root.parent / "probe-reason").write_text(result[1] or "")
    return result

with unittest.mock.patch.object(loaded_source, "_probe_children", side_effect=record):
    try:
        loaded_source.refuse_hidden_dependencies(root, (), core.POOL_CHILDREN)
    except RuntimeError as error:
        (root.parent / "bootstrapping").write_text(str(error))
        raise
    except exceptions.HiddenDependencyError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
"""


def test_an_unguarded_program_starts_only_one_set_of_probes(
    tmp_path: pathlib.Path,
) -> None:
    """Row 32: manager main replay fails at _inheriting before it starts a second probe set."""
    root = tmp_path / "project"
    (root / "yaml").mkdir(parents=True)
    (root / "yaml/__init__.py").write_text("")
    markers = tmp_path / "markers"
    markers.mkdir()
    script = tmp_path / "unguarded.py"
    script.write_text(f"ROOT = {str(root)!r}\nMARKERS = {str(markers)!r}\n" + _UNGUARDED_PIVOT)
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=root,
        env=helpers.cli_env(tmp_path / "home"),
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    item = f"yaml/ would replace module 'yaml' ({_hidden_description('yaml')})"
    reason = (tmp_path / "probe-reason").read_text()
    assert "exit 1" in reason, reason
    _assert_hidden_details(proc.stderr, [item], reason)
    assert len(list(markers.iterdir())) == 1, sorted(markers.iterdir())
    bootstrapping = (tmp_path / "bootstrapping").read_text()
    assert "bootstrapping" in bootstrapping
    assert "if __name__ == '__main__':" in bootstrapping


def test_a_bootstrapping_process_starts_no_tracker_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 32, for the TUI's tracker-only check: a process that is still bootstrapping, as a
    spawned child replaying its parent's main, refuses before it lists a folder or starts a
    probe. Pivot's own guard decides here: the trackers' probe asks `multiprocessing.spawn` for
    nothing, so no guard of `multiprocessing`'s can raise in its place."""
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        multiprocessing.process.current_process(), "_inheriting", True, raising=False
    )
    scandir = mocker.spy(os, "scandir")
    probe = mocker.spy(loaded_source, "_probe_children")
    with pytest.raises(RuntimeError) as caught:
        loaded_source.refuse_hidden_dependencies(root, (), executor_core.TRACKER_CHILDREN)
    assert "bootstrapping" in str(caught.value)
    assert "if __name__ == '__main__':" in str(caught.value)
    scandir.assert_not_called()
    probe.assert_not_called()


_TRACKER_CHECK = """\
import os
import pathlib
import sys
from pivot import exceptions, loaded_source
from pivot.executor import core

root = pathlib.Path(sys.argv[1])
# As discovery puts the project on the coordinator's path; the trackers start without it.
sys.path.insert(0, str(root))
# Variables set here, after Pivot's imports, reach only the children this process starts.
for assignment in sys.argv[2:]:
    name, _, value = assignment.partition("=")
    os.environ[name] = value
try:
    loaded_source.refuse_hidden_dependencies(root, (), core.TRACKER_CHILDREN)
except exceptions.HiddenDependencyError as error:
    print(str(error), file=sys.stderr)
    sys.exit(1)
core.start_resource_trackers()
print("TRACKERS_STARTED")
"""


def _helper_assert_tracker_check(proc: subprocess.CompletedProcess[str], refused: bool) -> None:
    """`_TRACKER_CHECK` refused the root's random.py by the trackers' measured imports, with no
    failed probe, or passed and the trackers started."""
    if refused:
        assert proc.returncode == 1, proc.stdout + proc.stderr
        item = f"random.py would replace module 'random' ({_hidden_description('random')})"
        _assert_hidden_details(proc.stderr, [item])
        assert "TRACKERS_STARTED" not in proc.stdout
    else:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "TRACKERS_STARTED" in proc.stdout, proc.stdout + proc.stderr
        assert "Traceback" not in proc.stderr, proc.stderr


@pytest.mark.parametrize(
    ("flags", "refused"),
    [
        pytest.param((), True, id="no-flag"),
        pytest.param(("-P",), False, id="safe-path"),
        pytest.param(("-I",), False, id="isolated"),
    ],
)
def test_the_trackers_start_path_follows_the_coordinators_path_flags(
    tmp_path: pathlib.Path, flags: tuple[str, ...], refused: bool
) -> None:
    """Multiprocessing's and loky's tracker launchers pass `-P` and `-I` on, so the
    trackers start without the working directory on their path and import no cwd random.py:
    they start. With neither flag the same check refuses random.py. The check is a script
    outside the project, so the coordinator itself imports no random.py with either."""
    proc = _helper_run_flagged_check(tmp_path, _TRACKER_CHECK, flags, "random.py")
    _helper_assert_tracker_check(proc, refused)


@pytest.mark.parametrize(
    ("flags", "assignment", "refused"),
    [
        pytest.param(("-P",), "PYTHONPATH=:", True, id="safe-path-empty-pythonpath-entries"),
        pytest.param(("-P",), "PYTHONPATH=", False, id="safe-path-empty-pythonpath"),
        pytest.param((), "PYTHONSAFEPATH=1", False, id="late-pythonsafepath"),
    ],
)
def test_the_trackers_start_path_follows_the_environment_they_inherit(
    tmp_path: pathlib.Path, flags: tuple[str, ...], assignment: str, refused: bool
) -> None:
    """The coordinator sets one variable after Pivot's imports, so only the trackers it
    starts read it at their start. Under `-P`, `PYTHONPATH=:` puts the working directory back
    on their start path, as CPython reads an empty entry, and the check refuses a cwd random.py
    by the trackers' measured imports; a wholly empty `PYTHONPATH` adds no folder, and they
    start. `PYTHONSAFEPATH=1` with no `-P` keeps the working directory off their start path,
    though the coordinator's own flags say nothing of it, and they start."""
    proc = _helper_run_flagged_check(
        tmp_path, _TRACKER_CHECK, flags, "random.py", args=(assignment,)
    )
    _helper_assert_tracker_check(proc, refused)


# Prepended to `_TRACKER_CHECK`: sets `PYTHONSAFEPATH=1` only in the process's C environment,
# which `os.environ` never shows but each child it starts inherits.
_C_SAFE_PATH = """\
import os

os.putenv("PYTHONSAFEPATH", "1")
"""


def test_the_trackers_start_path_follows_the_c_environment_they_inherit(
    tmp_path: pathlib.Path,
) -> None:
    """The coordinator starts outside safe-path mode, then sets `PYTHONSAFEPATH=1`
    with `os.putenv` alone. The trackers inherit it and start without the working directory on
    their path, so they import no cwd random.py: the check passes and they start."""
    proc = _helper_run_flagged_check(tmp_path, _C_SAFE_PATH + _TRACKER_CHECK, (), "random.py")
    _helper_assert_tracker_check(proc, False)


# Guarded: the manager's probe replays this script as its main.
_POOL_CHECK = """\
import pathlib
import sys
from pivot import exceptions, loaded_source
from pivot.executor import core

if __name__ == "__main__":
    root = pathlib.Path(sys.argv[1])
    sys.path.insert(0, str(root))
    try:
        loaded_source.refuse_hidden_dependencies(root, (), core.POOL_CHILDREN)
    except exceptions.HiddenDependencyError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    print("POOL_CHECK_PASSED")
"""


def test_a_workers_start_path_keeps_the_working_directory_under_safe_path(
    tmp_path: pathlib.Path,
) -> None:
    """Loky's worker launcher passes no interpreter flags, so under a `-P`
    coordinator a worker still starts with the working directory first and imports a cwd
    argparse.py at its start. The pool's check refuses it, though the trackers' check passes a
    cwd random.py under the same flag."""
    proc = _helper_run_flagged_check(tmp_path, _POOL_CHECK, ("-P",), "argparse.py")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    item = f"argparse.py would replace module 'argparse' ({_hidden_description('argparse')})"
    _assert_hidden_details(proc.stderr, [item])
    assert "POOL_CHECK_PASSED" not in proc.stdout


# `_POOL_CHECK` for the worker alone, so no other child's imports decide the refusal.
_WORKER_CHECK = """\
import pathlib
import sys
from pivot import exceptions, loaded_source
from pivot.executor import core

if __name__ == "__main__":
    root = pathlib.Path(sys.argv[1])
    sys.path.insert(0, str(root))
    try:
        loaded_source.refuse_hidden_dependencies(
            root, (), {"worker": core.CHILD_MODULES["worker"]}
        )
    except exceptions.HiddenDependencyError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    print("POOL_CHECK_PASSED")
"""


def test_a_workers_start_path_ignores_the_c_environment(tmp_path: pathlib.Path) -> None:
    """Loky starts each worker with a mapping built from `os.environ`, not the
    process's C environment, so `PYTHONSAFEPATH=1` set with `os.putenv` alone does not reach a
    worker: it still starts with the working directory first and imports a cwd argparse.py at
    its start. The worker's own check refuses it, though the manager and the trackers inherit
    the C environment."""
    proc = _helper_run_flagged_check(tmp_path, _C_SAFE_PATH + _WORKER_CHECK, (), "argparse.py")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    item = f"argparse.py would replace module 'argparse' ({_hidden_description('argparse')})"
    _assert_hidden_details(proc.stderr, [item])
    assert "POOL_CHECK_PASSED" not in proc.stdout


# Prepended to `_POOL_CHECK`, at module level: the manager's run of the script runs it too.
_SAFE_PATH_MAIN = """\
import sys

if sys.flags.safe_path:
    import html

    html.escape
"""


def test_the_managers_run_of_main_sees_the_managers_own_flags(tmp_path: pathlib.Path) -> None:
    """With no coordinator flags, multiprocessing's launcher starts the manager without
    `-P`, so its run of this main skips the `html` import, and the root's html.py hides nothing
    a child imports: the pool's check passes. A probe that ran main in safe-path mode would
    measure the `html` import and refuse html.py."""
    proc = _helper_run_flagged_check(tmp_path, _SAFE_PATH_MAIN + _POOL_CHECK, (), "html.py")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "POOL_CHECK_PASSED" in proc.stdout, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr


def _helper_run_flagged_check(
    tmp_path: pathlib.Path,
    program: str,
    flags: tuple[str, ...],
    entry: str,
    args: Sequence[str] = (),
) -> subprocess.CompletedProcess[str]:
    """Run `program` with the coordinator's `flags`, as a script outside a project whose root,
    also the working directory, holds `entry`, given the root and then `args`. Outside it, the
    coordinator itself imports no project module whichever flags it has."""
    root = tmp_path / "project"
    root.mkdir()
    (root / entry).write_text("VALUE = 1\n")
    script = tmp_path / "driver" / "check.py"
    script.parent.mkdir()
    script.write_text(program)
    return subprocess.run(
        [sys.executable, *flags, str(script), str(root), *args],
        cwd=root,
        env=helpers.cli_env(tmp_path / "home", PYTHONPATH=None, PYTHONSAFEPATH=None),
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )


@pytest.mark.parametrize("kind", ["gone", "unreadable", "file"])
def test_an_unlistable_folder_gives_no_candidate(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    kind: str,
) -> None:
    """Row 33: missing, permission-denied and non-directory roots give no candidate or probe."""
    root = tmp_path / "unlistable"
    match kind:
        case "gone":
            root.mkdir()
            root.rmdir()
        case "file":
            root.write_text("")
        case "unreadable":
            root.mkdir()
            (root / "random.py").write_text("")
            root.chmod(0)
            # Root can list mode-000 folders; force the same filesystem error on that account.
            mocker.patch.object(
                os, "scandir", autospec=True, side_effect=PermissionError(str(root))
            )
        case _:
            raise AssertionError(kind)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.syspath_prepend(root)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    spy = mocker.spy(loaded_source, "_probe_children")
    assert loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
    spy.assert_not_called()


def test_each_pool_start_probes_every_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 34: two checks of html and colorsys start one probe of each child for each check."""
    root = _hidden_project(tmp_path, monkeypatch, {"html/__init__.py": "", "colorsys.py": ""})
    spy = mocker.spy(loaded_source, "_probe_children")
    for _ in range(2):
        assert (
            loaded_source.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN) is None
        )
    assert [set(call.args[0]) for call in spy.call_args_list] == [
        set(executor_core.POOL_CHILDREN),
        set(executor_core.POOL_CHILDREN),
    ]


def test_pool_cleanup_does_not_refuse_a_project_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 35: cleanup still replaces the executor after a refusal without checking again."""
    item = f"yaml/ would replace module 'yaml' ({_hidden_description('yaml')})"
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": ""})
    _assert_hidden(root, (), [item])
    refuse = mocker.spy(loaded_source, "refuse_hidden_dependencies")
    fresh = mocker.patch.object(executor_core, "create_fresh_executor", autospec=True)
    executor_core._cleanup_worker_pool()
    fresh.assert_called_once_with(1, idle_timeout_s=None)
    refuse.assert_not_called()
