"""`loaded_source`: the source each user module was compiled from, as fingerprinting reads it."""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import io
import json
import linecache
import logging
import marshal
import os
import pathlib
import py_compile
import subprocess
import sys
import threading
import time
import types
import uuid
import zipfile
import zipimport
from collections.abc import Callable, Mapping, Sequence
from importlib import _bootstrap_external
from typing import cast, final, override

import pytest
import xxhash
from tests.fingerprint import source_races

from pivot import discovery, loaded_source
from pivot.executor import core as executor_core
from pivot.executor import worker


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
    _paused_wrapper(tmp_path, monkeypatch, "proxy")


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


@pytest.mark.parametrize("publisher", ["record", "record_loaded_module", "unreadable"])
def test_recorder_record_wins_over_an_admitted_unseen_scan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, publisher: str
) -> None:
    _ownership_order(tmp_path, monkeypatch, "O1", publisher)


@pytest.mark.parametrize("publisher", ["record", "record_loaded_module", "unreadable"])
def test_recorder_record_is_not_marked_unseen_after_a_scan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, publisher: str
) -> None:
    _ownership_order(tmp_path, monkeypatch, "O2", publisher)


@pytest.mark.parametrize("publisher", ["record", "record_loaded_module", "unreadable"])
def test_recorder_replaces_a_completed_unseen_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, publisher: str
) -> None:
    _ownership_order(tmp_path, monkeypatch, "O3", publisher)


@pytest.mark.parametrize("publisher", ["record", "record_loaded_module", "unreadable"])
def test_unseen_scan_preserves_an_existing_recorder_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, publisher: str
) -> None:
    _ownership_order(tmp_path, monkeypatch, "O4", publisher)


def _ownership_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, order: str, publisher: str
) -> None:
    path = tmp_path / "admitted.py"
    path.write_bytes(source_races.SOURCE)
    name = f"admitted_{uuid.uuid4().hex}"
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = _import_with(name, _TransformingLoader(name, str(path)), str(path))
    # This is an executed, non-pending candidate even after the pending-loader fast path exists.
    assert "__builtins__" in vars(module)
    _started_now(monkeypatch)
    reason = "the loader executed code for which it supplied no source"

    def publish() -> None:
        if order == "O3":
            assert module.__name__ in loaded_source._unseen
            assert loaded_source.digest(str(path)) is None
        match publisher:
            case "record":
                loaded_source.record(str(path), module.__name__, source_races.SOURCE)
            case "record_loaded_module":
                loaded_source.record_loaded_module(module, source_races.SOURCE)
            case "unreadable":
                loaded_source.record_loaded_module(module, None, reason)
            case _:
                raise AssertionError(publisher)

    source_races.ordered_scan(order, module.__name__, publish)
    path.write_bytes(source_races.EDITED)
    source_races.assert_owned(
        module,
        None if publisher == "unreadable" else source_races.SOURCE,
        reason if publisher == "unreadable" else None,
    )


@pytest.mark.parametrize("consumer", ["coordinator-worker-snapshot", "worker-stage-check"])
def test_pending_pivot_source_is_not_judged_before_recording(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, consumer: str
) -> None:
    name = f"pending_{uuid.uuid4().hex}"
    path = tmp_path / f"{name}.py"
    path.write_bytes(source_races.SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.delitem(sys.modules, name)
    stage = _load(tmp_path / "stage.py", "def stage():\n    return 1\n", monkeypatch)
    initial = loaded_source.digests_for_workers()
    loaded_source.set_coordinator(initial)
    gate = source_races.ImportGate(name, "O5")
    discovery.install_user_code_loader(str(tmp_path))
    with source_races.patched(loaded_source, "record", gate.record):
        gate.launch()
        try:
            if consumer == "coordinator-worker-snapshot":
                loaded_source.record_user_modules()
                gate.original_scan()
                snapshot = loaded_source.digests_for_workers()
                assert name not in snapshot
                assert source_races.stage_snapshot()[1] is None
            else:
                assert worker._untrusted_modules(
                    _stage_info(stage.stage, initial),
                    {},
                    frozenset(),
                    worker._StageImports(covered=frozenset(), added_in_window={name}),
                    tmp_path,
                ) == ([], [])
            assert name not in loaded_source.digests()
            assert name not in loaded_source._unseen
            assert name not in loaded_source._recorded_objects
        finally:
            gate.release.set()
            assert gate.importing is not None
            module = gate.importing.join()
    token, records = source_races.stage_snapshot()
    assert records is not None
    assert records[name] == _text(path, source_races.SOURCE)
    assert token == loaded_source._token_of(records)
    path.write_bytes(source_races.EDITED)
    source_races.assert_owned(module, source_races.SOURCE)


def _paused_wrapper(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: str,
    provisional: bool = True,
) -> None:
    name = f"wrapped_pending_{uuid.uuid4().hex}"
    path = tmp_path / f"{name}.py"
    entered = threading.Event()
    release = threading.Event()
    bridge = types.ModuleType(f"bridge_{uuid.uuid4().hex}")

    def pause() -> None:
        if provisional:
            loaded_source.record_modules([name])
        entered.set()
        source_races.wait(release)

    bridge.pause = pause
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    data = f"import {bridge.__name__}\n{bridge.__name__}.pause()\n\n".encode()
    data += source_races.SOURCE
    path.write_bytes(data)
    location = None
    match shape:
        case "proxy":
            loader = _proxy_around_cpythons_loader(name, str(path))
        case "exact":
            loader = importlib.machinery.SourceFileLoader(name, str(path))
        case "zip":
            archive = tmp_path / "lib.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr(f"{name}.py", data)
            loader = zipimport.zipimporter(str(archive))
            location = f"{archive}{os.sep}{name}.py"
        case _:
            raise AssertionError(shape)
    importing = source_races.Call(
        lambda: _import_through_the_recorder(name, loader, monkeypatch, location)
    ).start()
    try:
        source_races.wait(entered)
        if shape == "exact":
            assert loaded_source.digests()[name] == _text(path, data)
        elif provisional:
            assert _reason(name) == loaded_source._NO_SOURCE_RECORDED
        else:
            assert name not in loaded_source.digests()
        before = loaded_source.digests().get(name)
        loaded_source.record_unseen_modules()
        if provisional or shape == "exact":
            assert loaded_source.digests()[name] == before
            assert name not in loaded_source._unseen
        else:
            assert name in loaded_source._unseen
            assert loaded_source.digest(str(path)) is None
            assert loaded_source.check_stage({}, (), {name}, "", None) == ([], [name])
    finally:
        release.set()
        module = importing.join()
    if shape == "zip":
        with zipfile.ZipFile(tmp_path / "lib.zip", "w") as zipped:
            zipped.writestr(f"{name}.py", source_races.EDITED)
    else:
        path.write_bytes(source_races.EDITED)
    if shape == "proxy":
        reason = _reason(name)
        assert reason.startswith(_untrusted(_ProxyLoader))
        source_races.assert_owned(module, None, reason)
    else:
        source_races.assert_owned(module, data)


def test_a_pending_zip_record_becomes_the_recorders_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paused_wrapper(tmp_path, monkeypatch, "zip")


def test_a_wrapped_loader_does_not_mistake_a_scanner_record_for_its_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paused_wrapper(tmp_path, monkeypatch, "proxy", provisional=False)


def test_an_exact_source_wrapper_keeps_its_early_record_while_its_body_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paused_wrapper(tmp_path, monkeypatch, "exact")


@pytest.mark.parametrize("order", source_races.ORDERS)
def test_startup_import_respects_recorder_order_in_the_initializer(
    tmp_path: pathlib.Path, order: str
) -> None:
    (tmp_path / "startup_plugin.py").write_bytes(source_races.SOURCE)
    startup = tmp_path / "startup"
    startup.mkdir()
    runtime = pathlib.Path(source_races.__file__)
    (startup / "sitecustomize.py").write_text(
        source_races.load_runtime(runtime)
        + f"sys.path.insert(0, {str(tmp_path)!r})\n"
        + f"_module.initializer({str(tmp_path)!r}, {order!r})\n"
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join([str(startup), *sys.path])
    done = subprocess.run(
        [sys.executable, "-c", "print('initializer-finished')"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stderr == "", done.stderr
    lines = done.stdout.splitlines()
    assert lines[-1] == "initializer-finished", done.stdout
    report = json.loads(lines[-2])
    assert report["parent"] == os.getpid()
    assert report["pid"] != os.getpid()
    assert report["record"] == _text(tmp_path / "startup_plugin.py", source_races.SOURCE)
    assert report["unseen"] is False
    assert report["check"] == [[], []]


def test_prune_does_not_delete_a_record_published_after_its_old_decision(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "pruning.py"
    path.write_bytes(source_races.SOURCE)
    module = _import_before_recorder(path, monkeypatch)
    reached = threading.Event()
    release = threading.Event()
    attempted = threading.Event()
    pruning_thread = list[int]()
    real_module_file = loaded_source._module_file

    # Base-only red-run observer: pause after the old decision, at the deletion line.
    # Remove this line lookup, trace callback, and trace installation after saving that run.
    delete_line: int | None = None
    if not hasattr(loaded_source, "_claim"):
        lines, first_line = inspect.getsourcelines(loaded_source.prune)
        delete_line = first_line + next(
            index for index, line in enumerate(lines) if line.strip() == "del _by_module[name]"
        )

    type Trace = Callable[[types.FrameType, str, object], Trace | None]

    def before_base_delete(frame: types.FrameType, event: str, arg: object) -> Trace | None:
        if frame.f_code is not loaded_source.prune.__code__:
            return None
        if (
            event == "line"
            and frame.f_lineno == delete_line
            and frame.f_locals.get("name") == module.__name__
        ):
            reached.set()
            source_races.wait(release)
        return before_base_delete

    def module_file(candidate: types.ModuleType) -> str | None:
        result = real_module_file(candidate)
        if candidate is module and threading.get_ident() in pruning_thread:
            reached.set()
            source_races.wait(release)
        return result

    monkeypatch.setattr(loaded_source, "_module_file", module_file)
    _started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    assert module.__name__ in loaded_source._unseen
    assert loaded_source.getsource(module.value) == source_races.SOURCE.decode()

    def prune() -> None:
        pruning_thread.append(threading.get_ident())
        previous = sys.gettrace()
        if delete_line is not None:
            sys.settrace(before_base_delete)
        try:
            loaded_source.prune()
        finally:
            sys.settrace(previous)

    def publish() -> None:
        attempted.set()
        loaded_source.record(str(path), module.__name__, source_races.SOURCE)

    writing = source_races.Call(publish)
    pruning = source_races.Call(prune).start()
    try:
        source_races.wait(reached)
        writing.start()
        source_races.wait(attempted)
        lock = source_races.source_lock()
        if lock is None or not lock.locked():
            writing.join()
    finally:
        release.set()
    pruning.join()
    writing.join()
    assert loaded_source.digests().get(module.__name__) == _text(path, source_races.SOURCE), (
        "prune deleted the recorder's replacement record"
    )
    path.write_bytes(source_races.EDITED)
    source_races.assert_owned(module, source_races.SOURCE)


@pytest.mark.parametrize(
    "resident",
    [
        "absent",
        "not-module",
        "same-path",
        "other-path",
        "empty-source",
        "self-replacement",
        "file-removed",
        "file-changed",
        "no-source-file",
    ],
)
def test_source_ownership_follows_the_loaded_module_object(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, resident: str
) -> None:
    path = tmp_path / "object.py"
    module = _load(path, source_races.SOURCE.decode(), monkeypatch)
    name = module.__name__
    loaded_source.getsource(module.value)
    old_snapshot = loaded_source.snapshot_files([name])
    match resident:
        case "file-removed":
            monkeypatch.delattr(module, "__file__")
            loaded_source.prune()
            path.write_bytes(source_races.EDITED)
            source_races.assert_owned(module, source_races.SOURCE)
            return
        case "file-changed":
            monkeypatch.setattr(module, "__file__", str(tmp_path / "misleading.py"))
            loaded_source.prune()
            path.write_bytes(source_races.EDITED)
            source_races.assert_owned(module, source_races.SOURCE)
            return
        case "self-replacement":
            replacement = types.ModuleType(name)
            vars(replacement).update(vars(module))
            monkeypatch.setitem(sys.modules, name, replacement)
            loaded_source.record_modules([name])
            path.write_bytes(source_races.EDITED)
            source_races.assert_owned(replacement, source_races.SOURCE)
            return
        case "empty-source":
            loaded_source.record_loaded_module(module, b"")
            loaded_source.prune()
            assert loaded_source.digests()[name] == _text(path, b"")
            assert loaded_source.digest(str(path)) == xxhash.xxh64(b"").hexdigest()
            assert name not in loaded_source._unseen
            assert loaded_source.check_stage({}, (), {name}, "", None) == ([], [])
            return
        case "absent":
            monkeypatch.delitem(sys.modules, name)
        case "not-module":
            monkeypatch.setitem(sys.modules, name, cast("types.ModuleType", object()))
        case "no-source-file":
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        case "same-path" | "other-path":
            replacement = types.ModuleType(name)
            replacement.__file__ = str(path if resident == "same-path" else tmp_path / "other.py")
            monkeypatch.setitem(sys.modules, name, replacement)
    loaded_source.prune()
    assert name not in loaded_source.digests()
    assert loaded_source.digest(str(path)) is None
    assert str(path) not in linecache.cache
    assert name not in loaded_source._unseen
    if resident == "no-source-file":
        loaded_source.record_modules([name])
        loaded_source.record_unseen_modules()
        assert name not in loaded_source.digests()
    path.write_bytes(source_races.EDITED)
    assert loaded_source.changed_files(old_snapshot) == [str(path)]
    assert loaded_source.check_stage({}, (), {name}, "", None) == ([], [])
    assert loaded_source.token() == loaded_source._token_of(loaded_source.digests())


@pytest.mark.parametrize("replacement", ["absent", "not-module", "same-path", "other-path"])
def test_an_admitted_scan_cannot_claim_a_replaced_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    path = tmp_path / "stale_candidate.py"
    path.write_bytes(source_races.SOURCE)
    old = _import_before_recorder(path, monkeypatch)
    _started_now(monkeypatch)
    schedule = source_races.ScanOrder("O1", old.__name__)
    scanning = source_races.Call(schedule.scan).start()
    new = types.ModuleType(old.__name__)
    new_path = path if replacement == "same-path" else tmp_path / "new.py"
    new.__file__ = str(new_path)
    exec(compile(source_races.SOURCE, str(new_path), "exec"), vars(new))
    try:
        source_races.wait(schedule.boundary)
        match replacement:
            case "absent":
                monkeypatch.delitem(sys.modules, old.__name__)
            case "not-module":
                monkeypatch.setitem(sys.modules, old.__name__, cast("types.ModuleType", object()))
            case _:
                monkeypatch.setitem(sys.modules, old.__name__, new)
                loaded_source.record_loaded_module(new, source_races.SOURCE)
    finally:
        schedule.resume.set()
    scanning.join()
    if replacement in ("absent", "not-module"):
        assert old.__name__ not in loaded_source.digests()
        assert loaded_source.digest(str(path)) is None
        assert old.__name__ not in loaded_source._unseen
        loaded_source.prune()
        assert old.__name__ not in loaded_source.digests()
        assert loaded_source.check_stage({}, (), {old.__name__}, "", None) == ([], [])
        assert loaded_source.token() == loaded_source._token_of(loaded_source.digests())
    else:
        new_path.write_bytes(source_races.EDITED)
        source_races.assert_owned(new, source_races.SOURCE)
        if replacement == "other-path":
            assert loaded_source.digest(str(path)) is None


class _DerivedProjectSourceLoader(discovery._ProjectSourceLoader):
    """An inherited implementation is not the exact loader class."""


@pytest.mark.parametrize("scanner", ["record_modules", "record_unseen_modules"])
@pytest.mark.parametrize(
    "state",
    [
        "pending",
        "recorded",
        "builtins-empty",
        "builtins-none",
        "builtins-normal",
        "subclass",
        "foreign-same-name",
        "discovery-missing",
        "loader-missing",
    ],
)
def test_only_an_unexecuted_exact_pivot_source_loader_is_deferred(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    scanner: str,
    state: str,
    record_property: Callable[[str, object], None],
) -> None:
    record_property("python", sys.version)
    name = f"boundary_{uuid.uuid4().hex}"
    path = tmp_path / f"{name}.py"
    path.write_bytes(source_races.SOURCE)
    loader = discovery._ProjectSourceLoader(name, str(path))
    spec = discovery._original_spec_from_file_location(name, path, loader=loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    assert "__builtins__" not in vars(module), sys.version
    match state:
        case "recorded":
            code = loader.get_code(name)
            assert code is not None
            assert "__builtins__" not in vars(module), sys.version
        case "builtins-empty":
            vars(module)["__builtins__"] = {}
        case "builtins-none":
            vars(module)["__builtins__"] = None
        case "builtins-normal":
            vars(module)["__builtins__"] = {"len": len}
        case "subclass":
            spec.loader = _DerivedProjectSourceLoader(name, str(path))
        case "foreign-same-name":
            foreign = type("_ProjectSourceLoader", (object,), {"__module__": "pivot.discovery"})
            spec.loader = cast("importlib.abc.Loader", foreign())
        case "discovery-missing":
            monkeypatch.delitem(sys.modules, "pivot.discovery")
        case "loader-missing":
            spec.loader = None
            module.__loader__ = None
    if scanner == "record_modules":
        loaded_source.record_modules([name])
    else:
        loaded_source.record_unseen_modules()
    if state == "pending":
        assert name not in loaded_source.digests()
        assert name not in loaded_source._recorded_objects
        code = loader.get_code(name)
        assert code is not None
        assert "__builtins__" not in vars(module), sys.version
        exec(code, vars(module))
        assert "__builtins__" in vars(module), sys.version
        path.write_bytes(source_races.EDITED)
        source_races.assert_owned(module, source_races.SOURCE)
    elif state == "recorded":
        assert loaded_source.digests()[name] == _text(path, source_races.SOURCE)
    elif scanner == "record_unseen_modules":
        assert loaded_source.digest(str(path)) is None
        assert loaded_source.digests()[name].split("\0")[1] == ""
        assert name in loaded_source._unseen
        assert loaded_source.check_stage({}, (), {name}, "", None) == ([], [name])
    else:
        assert name not in loaded_source.digests()
        assert name not in loaded_source._recorded_objects


@pytest.mark.parametrize("failure", ["compile", "read"])
def test_failed_pending_import_can_be_retried_without_source_state_leaks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    name = f"retry_{uuid.uuid4().hex}"
    path = tmp_path / f"{name}.py"
    if failure == "compile":
        path.write_text("def broken(:\n")
    loader = discovery._ProjectSourceLoader(name, str(path))
    original = discovery._ProjectSourceLoader.get_code

    def scan_before_code(
        self: discovery._ProjectSourceLoader, fullname: str
    ) -> types.CodeType | None:
        loaded_source.record_modules([fullname])
        loaded_source.record_unseen_modules()
        return original(self, fullname)

    with monkeypatch.context() as patch:
        patch.setattr(discovery._ProjectSourceLoader, "get_code", scan_before_code)
        with pytest.raises(SyntaxError if failure == "compile" else FileNotFoundError):
            _import_through_the_recorder(name, loader, monkeypatch)
    assert name not in sys.modules
    loaded_source.prune()
    assert name not in loaded_source.digests()
    assert name not in loaded_source._unseen
    assert name not in loaded_source._recorded_objects
    assert loaded_source.digest(str(path)) is None
    assert str(path) not in linecache.cache
    path.write_bytes(source_races.SOURCE)
    module = _import_through_the_recorder(name, loader, monkeypatch)
    path.write_bytes(source_races.EDITED)
    source_races.assert_owned(module, source_races.SOURCE)


def test_source_publication_cannot_cache_an_obsolete_token(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load(tmp_path / "token.py", source_races.SOURCE.decode(), monkeypatch)
    replacement_path = tmp_path / "new_token.py"
    loaded_source.digests_for_workers()
    monkeypatch.setattr(loaded_source, "_token", None)
    hashing = threading.Event()
    release = threading.Event()
    attempted = threading.Event()
    original = loaded_source._token_of
    reader_id = list[int]()

    def paused_hash(records: Mapping[str, str]) -> str:
        result = original(records)
        if threading.get_ident() in reader_id:
            hashing.set()
            source_races.wait(release)
        return result

    def read() -> str:
        reader_id.append(threading.get_ident())
        return loaded_source.token()

    def publish() -> None:
        attempted.set()
        module.__file__ = str(replacement_path)
        exec(
            compile(b"def value():\n    return 2\n", str(replacement_path), "exec"),
            vars(module),
        )
        loaded_source.record_loaded_module(module, b"def value():\n    return 2\n")

    monkeypatch.setattr(loaded_source, "_token_of", paused_hash)
    reading = source_races.Call(read).start()
    try:
        source_races.wait(hashing)
        writing = source_races.Call(publish).start()
        source_races.wait(attempted)
        lock = source_races.source_lock()
        if lock is None or not lock.locked():
            writing.join()
    finally:
        release.set()
    reading.join()
    writing.join()
    records = loaded_source.digests()
    assert records[module.__name__] == _text(replacement_path, b"def value():\n    return 2\n")
    assert loaded_source.digest(str(tmp_path / "token.py")) is None
    assert loaded_source.token() == original(records)
    token, sent = source_races.stage_snapshot()
    assert sent == records
    assert token == original(records)
    assert loaded_source.digests_for_workers() == records
    assert source_races.stage_snapshot() == (original(records), None)
    replacement_path.write_bytes(source_races.EDITED)
    source_races.assert_owned(
        module, b"def value():\n    return 2\n", source="def value():\n    return 2\n", value=2
    )


def _reentrant_source_recording(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper = tmp_path / f"reentrant_{uuid.uuid4().hex}.py"
    helper.write_bytes(source_races.SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, helper.stem, types.ModuleType(helper.stem))
    monkeypatch.delitem(sys.modules, helper.stem)
    discovery.install_user_code_loader(str(tmp_path))
    original = os.path.realpath
    importing = False

    def import_while_resolving(path: str, *, strict: bool = False) -> str:
        nonlocal importing
        if not importing:
            importing = True
            try:
                importlib.import_module(helper.stem)
            finally:
                importing = False
        return original(path, strict=strict)

    monkeypatch.setattr(os.path, "realpath", import_while_resolving)
    module = (
        source_races.Call(
            lambda: _load(tmp_path / "outer.py", source_races.SOURCE.decode(), monkeypatch)
        )
        .start()
        .join()
    )
    assert loaded_source.digests()[module.__name__] == _text(
        tmp_path / "outer.py", source_races.SOURCE
    )
    assert loaded_source.digests()[helper.stem] == _text(helper, source_races.SOURCE)
    (tmp_path / "outer.py").write_bytes(source_races.EDITED)
    helper.write_bytes(source_races.EDITED)
    source_races.assert_owned(module, source_races.SOURCE)
    imported = sys.modules[helper.stem]
    assert isinstance(imported, types.ModuleType)
    source_races.assert_owned(imported, source_races.SOURCE)


def test_source_recording_allows_reentrant_imports(tmp_path: pathlib.Path) -> None:
    program = (
        f"import sys\nsys.path[:] = {sys.path!r}\n"
        "import pathlib, pytest\n"
        "from tests.fingerprint import test_loaded_source\n"
        "with pytest.MonkeyPatch.context() as patch:\n"
        f"    test_loaded_source._reentrant_source_recording(pathlib.Path({str(tmp_path)!r}), patch)\n"
        "print('reentrant-import-complete')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=90, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip() == "reentrant-import-complete"


def test_a_forked_child_does_not_inherit_a_held_source_record_lock(
    tmp_path: pathlib.Path,
) -> None:
    program = (
        source_races.load_runtime(pathlib.Path(source_races.__file__))
        + f"""
import contextlib, os, pathlib, signal, threading, types
from pivot import loaded_source
held = threading.Event()
release = threading.Event()
lock = _module.source_lock()
def holder():
    with lock if lock is not None else contextlib.nullcontext():
        held.set()
        _module.wait(release)
thread = threading.Thread(target=holder)
thread.start()
_module.wait(held)
pid = os.fork()
if pid == 0:
    signal.alarm(10)
    loaded_source.digests()
    loaded_source.token()
    name = 'fork_child'
    module = types.ModuleType(name)
    module.__file__ = {str(tmp_path / "child.py")!r}
    sys.modules[name] = module
    loaded_source.record(module.__file__, name, _module.SOURCE)
    exec(compile(_module.SOURCE, module.__file__, 'exec'), vars(module))
    records = loaded_source.digests_for_workers()
    assert records[name] == _module.text(pathlib.Path(module.__file__), _module.SOURCE)
    assert _module.stage_snapshot()[1] is None
    assert loaded_source._process_start_ns() is None
    pathlib.Path(module.__file__).write_bytes(_module.EDITED)
    _module.assert_owned(module, _module.SOURCE)
    os._exit(0)
try:
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0, status
finally:
    release.set()
    thread.join(30)
assert not thread.is_alive()
print('fork-read-and-record-complete')
"""
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip() == "fork-read-and-record-complete"


def test_empty_source_is_a_readable_fallback_until_a_recorder_claims_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "empty.py"
    path.write_bytes(b"")
    module = _import_before_recorder(path, monkeypatch)
    name = module.__name__
    _started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    assert loaded_source.digests()[name] == _text(path, b"")
    assert loaded_source.digest(str(path)) == xxhash.xxh64(b"").hexdigest()
    assert name in loaded_source._unseen
    loaded_source.record_loaded_module(module, b"")
    loaded_source.prune()
    assert loaded_source.digests()[name] == _text(path, b"")
    assert name not in loaded_source._unseen
    assert loaded_source.check_stage({}, (), {name}, "", None) == ([], [])


@pytest.mark.parametrize("snapshot", ["workers", "stage"])
def test_worker_and_stage_snapshots_describe_one_publication(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, snapshot: str
) -> None:
    path = tmp_path / "snapshot.py"
    module = _load(path, source_races.SOURCE.decode(), monkeypatch)
    replacement_path = tmp_path / "snapshot_new.py"
    started_with = loaded_source.digests_for_workers()
    boundary = threading.Event()
    release = threading.Event()
    paused = False

    def observe(frame: types.FrameType, event: str, arg: object) -> None:
        nonlocal paused
        if not paused and event == "return" and frame.f_code is loaded_source.token.__code__:
            paused = True
            boundary.set()
            source_races.wait(release)

    def read() -> tuple[str, dict[str, str] | None] | dict[str, str]:
        previous = sys.getprofile()
        sys.setprofile(observe)
        try:
            if snapshot == "workers":
                return loaded_source.digests_for_workers()
            return source_races.stage_snapshot()
        finally:
            sys.setprofile(previous)
            boundary.set()

    reading = source_races.Call(read).start()
    try:
        source_races.wait(boundary)
        module.__file__ = str(replacement_path)
        exec(compile(b"def value():\n    return 2\n", str(replacement_path), "exec"), vars(module))
        loaded_source.record_loaded_module(module, b"def value():\n    return 2\n")
    finally:
        release.set()
    delivered = reading.join()
    current = loaded_source.digests()
    assert current[module.__name__] == _text(replacement_path, b"def value():\n    return 2\n")
    assert loaded_source.digest(str(path)) is None
    if isinstance(delivered, dict):
        token, stage_records = source_races.stage_snapshot()
        assert token == loaded_source._token_of(current)
        assert stage_records == (None if delivered == current else current)
    else:
        token, stage_records = delivered
        assert token == loaded_source._token_of(
            started_with if stage_records is None else stage_records
        )
    replacement_path.write_bytes(source_races.EDITED)
    source_races.assert_owned(
        module, b"def value():\n    return 2\n", source="def value():\n    return 2\n", value=2
    )
