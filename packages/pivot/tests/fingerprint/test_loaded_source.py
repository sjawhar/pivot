"""`loaded_source`: the source each user module was compiled from, as fingerprinting reads it."""

import gc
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
import operator
import os
import pathlib
import py_compile
import subprocess
import sys
import threading
import time
import types
import uuid
import warnings
import zipfile
import zipimport
from collections.abc import Callable, Mapping, Sequence
from importlib import _bootstrap_external
from typing import Any, cast, final, override

import psutil
import pytest
import xxhash
from tests import helpers, test_import_origin
from tests.fingerprint import source_races

from pivot import discovery, exceptions, fingerprint, loaded_source, skip
from pivot.executor import core as executor_core
from pivot.executor import worker
from pivot.storage import disk

pytestmark = pytest.mark.usefixtures("isolated_record")


def _load(path: pathlib.Path, text: str, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Write `text` to `path`, compile and run it as a module, and record it as loaded."""
    data = text.encode()
    path.write_bytes(data)
    name = f"loaded_{uuid.uuid4().hex}"
    loader = discovery._ProjectSourceLoader(name, str(path))
    spec = importlib.util.spec_from_file_location(name, path, loader=loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    loader.exec_module(module)
    return module


_import_with = source_races.import_with
_text = source_races.text


def test_fake_module_instances_in_sys_modules_do_not_break_source_recording(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `_cffi_backend.Lib`-style fake module must not hide readable, reusable user source."""
    fake = type("_FakeModule", (), {"__class__": types.ModuleType})()
    assert isinstance(cast("object", fake), types.ModuleType)
    assert not issubclass(type(fake), types.ModuleType)
    fake_name = f"fake_cffi_{uuid.uuid4().hex}"
    plain_name = f"not_a_module_{uuid.uuid4().hex}"
    monkeypatch.setitem(sys.modules, fake_name, cast("types.ModuleType", cast("object", fake)))
    monkeypatch.setitem(sys.modules, plain_name, cast("types.ModuleType", object()))
    name = f"real_source_{uuid.uuid4().hex}"
    text = 'def value() -> str:\n    return "alpha"\n'
    pipeline = helpers.discover_project(
        tmp_path,
        monkeypatch,
        {f"{name}.py": text},
        f"import {name}\n"
        + "from pivot import Pipeline, stage\n\n\n"
        + "@stage\n"
        + "def use() -> str:\n"
        + f"    return {name}.value()\n\n\n"
        + 'with Pipeline("p") as pipeline:\n'
        + "    use()\n",
    )
    module = sys.modules[name]
    stage = pipeline.get_stage("p/use")["func"]
    loaded_source.record_user_modules()
    loaded_source.record_unseen_modules()
    loaded_source.prune()

    path = tmp_path / "project" / f"{name}.py"
    assert loaded_source.digests()[name] == _text(path, text.encode())
    assert loaded_source.getsource(module.value) == text
    manifest = fingerprint.get_stage_fingerprint(stage)
    assert "self:use" in manifest
    assert skip.unreadable_source_modules(manifest) == set()
    assert loaded_source.check_stage(manifest, (), {name}, "", None) == ([], [])
    assert fake_name not in loaded_source.digests()
    assert plain_name not in loaded_source.digests()

    path.write_text(text.replace("alpha", "bravo"))
    assert module.value() == "alpha"
    assert loaded_source.getsource(module.value) == text
    assert fingerprint.get_stage_fingerprint(stage) == manifest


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


def test_mutating_linecache_cannot_change_cached_recorded_text(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "immutable_lines.py"
    text = "def value():\n    return 'captured immutable lines'\n"
    module = _load(path, text, monkeypatch)
    assert loaded_source.getsource(module.value) == text
    entry = linecache.cache[str(path)]
    assert len(entry) == 4
    entry[2][:] = ["def value():\n", "    return 'corrupted pin'\n"]
    assert loaded_source.getsource(module.value) == text
    restored = linecache.cache[str(path)]
    assert len(restored) == 4
    assert restored[2] == text.splitlines(keepends=True)


def test_mutating_returned_records_does_not_change_bulk_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bulk_cache.py"
    module = _load(path, source_races.SOURCE_TEXT, monkeypatch)
    stage_token, carried = loaded_source.stage_records()
    expected = {module.__name__: _text(path, source_races.SOURCE)}
    assert carried == expected
    assert carried is not None
    carried.clear()
    sent = loaded_source.digests_for_workers()
    assert sent == expected
    sent.clear()
    assert loaded_source.digests() == expected
    assert loaded_source.stage_records() == (stage_token, None)
    assert loaded_source.getsource(module.value) == source_races.SOURCE_TEXT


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
    """The initializer arguments carry the bulk records and remember their token: a stage with no
    manifest or source selection then carries only that token, and carries the records once a
    later publication (here, loading another module) changes them."""
    _load(tmp_path / "one.py", "VALUE = 1\n", monkeypatch)

    kwargs = executor_core._requested_reusable_executor_kwargs(None, None)
    initargs = cast("tuple[object, ...]", kwargs["initargs"])

    assert initargs[2] == loaded_source.digests()
    assert loaded_source.stage_records() == (loaded_source.token(), None)

    _load(tmp_path / "two.py", "VALUE = 2\n", monkeypatch)

    assert loaded_source.stage_records() == (loaded_source.token(), loaded_source.digests())


class _TransformingLoader(importlib.machinery.SourceFileLoader):
    """A source loader subclass, as a tool that rewrites source before compiling it has."""


def test_the_test_source_fixture_does_not_authorize_a_project_modules_unknown_code(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "unrecorded_project.py"
    path.write_bytes(b'def value():\n    return "unrecorded"\n')
    name = f"unrecorded_{uuid.uuid4().hex}"
    loader = _TransformingLoader(name, str(path))
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = _import_with(name, loader, str(path))

    assert module.value() == "unrecorded"
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    manifest = fingerprint.get_stage_fingerprint(module.value)
    assert skip.unreadable_source_modules(manifest) == {name}


_started_now = source_races.started_now


def _reason(name: str) -> str:
    return loaded_source._record_fields(loaded_source.digests()[name])[2]


def _unseen(why: str) -> str:
    """The reason recorded for a module no recorder saw compile, for `why`."""
    return loaded_source._unseen_reason(why)


def _start_at(monkeypatch: pytest.MonkeyPatch, started: int) -> None:
    """Make `started` the start this process reads, with no step of the wall clock since Pivot's
    import."""
    start = loaded_source._Start(started, started)
    monkeypatch.setattr(loaded_source, "_process_start_ns", lambda: start)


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
    module = helpers.import_before_recorder(path, monkeypatch)
    _started_now(monkeypatch)

    loaded_source.record_unseen_modules()
    path.write_text('def value():\n    return "v2, edited"\n')

    assert loaded_source.digests()[module.__name__] == _text(path, data)
    assert '"v1"' in loaded_source.getsource(module.value)


def test_judging_a_preloaded_module_repeats_none_of_its_syntax_warnings(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module imported before the recorder, whose text CPython warns about (an invalid escape
    sequence), showed that SyntaxWarning at its import. Judging it (`record_unseen_modules`),
    which compiles its bytes and parses them for its claim, records it from its file and shows
    no warning again."""
    path = tmp_path / "preloaded.py"
    data = b'PATTERN = "\\d"\n'
    path.write_bytes(data)
    module = helpers.import_before_recorder(path, monkeypatch)
    _started_now(monkeypatch)
    # A parse is kept by the bytes: these may be kept from an earlier test of this process.
    loaded_source._parsed_source.cache_clear()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded_source.record_unseen_modules()

    assert loaded_source.digests()[module.__name__] == _text(path, data)
    assert [str(item.message) for item in caught if item.category is SyntaxWarning] == []


@final
class _ReportingLock:
    """A lock that sets `blocked` when a thread finds it held, before that thread waits for it."""

    def __init__(self, blocked: threading.Event) -> None:
        self._lock = threading.Lock()
        self._blocked = blocked

    def __enter__(self) -> None:
        if not self._lock.acquire(blocking=False):
            self._blocked.set()
            self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self._lock.release()


def test_a_compile_and_a_parse_on_two_threads_at_once_leave_the_warning_filters_as_they_were(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pivot compiles a module's bytes (`_compiled_source`) and parses them (`_parsed_source`)
    with warnings ignored, which `warnings.catch_warnings` does by saving the process's filters
    and putting them back after. A compile and a parse on two threads, the compile ending once
    the parse has begun, leave the filters as they were before both, with no ignore-all filter
    left to lose a user thread's warnings: the parse waits for the compile to end."""
    settled, compiled_inside = threading.Event(), threading.Event()
    compile_on, parse_on = threading.Event(), threading.Event()
    monkeypatch.setattr(loaded_source, "_IGNORING_WARNINGS", _ReportingLock(settled))
    real = warnings.simplefilter

    def pausing(*arguments: Any, **keywords: Any) -> None:
        real(*arguments, **keywords)
        if threading.current_thread() is compiling:
            compiled_inside.set()
            compile_on.wait(timeout=60)
        elif threading.current_thread() is parsing:
            settled.set()
            parse_on.wait(timeout=60)

    compiling = threading.Thread(target=loaded_source._compiled_source, args=(b"x = 1\n", "x.py"))
    parsing = threading.Thread(target=loaded_source._parsed_source, args=(b"y = 2\n",))
    loaded_source._parsed_source.cache_clear()
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        before = list(warnings.filters)
        monkeypatch.setattr(warnings, "simplefilter", pausing)
        compiling.start()
        assert compiled_inside.wait(timeout=60)
        parsing.start()
        # The parse has begun once it ignores warnings itself or waits for the compile's lock.
        assert settled.wait(timeout=60)
        compile_on.set()
        compiling.join(timeout=60)
        parse_on.set()
        parsing.join(timeout=60)
        after = list(warnings.filters)

    assert after == before


def test_an_unchanged_preloaded_file_does_not_authorize_a_function_compiled_from_other_text(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A function compiled from other text, under the module's file name and first line and with
    the module's namespace as its globals, is not code of the module's unchanged file: recording
    that file keeps the module's own function readable, and the other function is unreadable,
    never described by the file's definition."""
    path = tmp_path / "preloaded.py"
    data = b'def value():\n    return "v1"\n'
    path.write_bytes(data)
    module = helpers.import_before_recorder(path, monkeypatch)
    namespace = vars(module)
    original = module.value
    exec(compile('def value():\n    return "other"\n', str(path), "exec"), namespace)
    other = module.value
    assert other.__code__.co_filename == original.__code__.co_filename
    assert other.__code__.co_firstlineno == original.__code__.co_firstlineno
    assert other.__globals__ is original.__globals__ is namespace
    namespace["value"] = original
    namespace["other"] = other
    _started_now(monkeypatch)

    loaded_source.record_unseen_modules()
    path.write_text('def value():\n    return "v2, edited"\n')

    assert loaded_source.digests()[module.__name__] == _text(path, data)
    assert '"v1"' in loaded_source.getsource(original)
    assert not skip.unreadable_source_modules(fingerprint.get_stage_fingerprint(original))
    assert other() == "other"
    with pytest.raises(OSError):
        loaded_source.getsource(other)
    manifest = fingerprint.get_stage_fingerprint(other)
    assert skip.unreadable_source_modules(manifest) == {module.__name__}, manifest


def _stage_outcome(function: Callable[..., object], module_name: str) -> str:
    """How fingerprinting takes a stage of `function`: `readable`, or `unreadable` when the
    manifest carries the native unreadable-source mark of `module_name` alone, so the stage
    reruns."""
    manifest = fingerprint.get_stage_fingerprint(function)
    marks = skip.unreadable_source_modules(manifest)
    return {frozenset(): "readable", frozenset({module_name}): "unreadable"}.get(
        frozenset(marks), f"marks {sorted(marks)}"
    )


def _record_preloaded_file_beside_other_text(
    path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str, other_text: str, target: str
) -> tuple[types.ModuleType, types.FunctionType, types.FunctionType, str]:
    """Write `text` to `path` and import it before the recorder; run `other_text`, compiled under
    the same file name, in the module's namespace, and check that its `target` has code equal to
    the file's. Then bind the first name of `target` to the file's object again and `other` to the
    other text's, record the unchanged file and edit it, and check that the record holds the
    file's text and that the file's `target` keeps its source and a readable stage. Return the
    module, the file's `target`, the other text's `target` and the source of the file's one."""
    path.write_bytes(text.encode())
    module = helpers.import_before_recorder(path, monkeypatch)
    namespace = vars(module)
    name = target.partition(".")[0]
    original_root = namespace[name]
    original: types.FunctionType = operator.attrgetter(target)(module)
    exec(compile(other_text, str(path), "exec"), namespace)
    other: types.FunctionType = operator.attrgetter(target)(module)
    assert other.__code__ == original.__code__, "defaults are not part of a function's code"
    assert other.__code__.co_filename == original.__code__.co_filename
    assert other.__code__.co_firstlineno == original.__code__.co_firstlineno
    assert other.__code__.co_qualname == original.__code__.co_qualname
    assert other.__globals__ is original.__globals__ is namespace
    namespace["other"] = namespace[name]
    namespace[name] = original_root
    _started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    path.write_text('EDITED = "after the record"\n')

    assert loaded_source.digests()[module.__name__] == _text(path, text.encode())
    original_source = loaded_source.getsource(original)
    assert original_source in text, original_source
    assert _stage_outcome(original, module.__name__) == "readable"
    return module, original, other, original_source


@pytest.mark.parametrize(
    ("text", "other_text", "target"),
    [
        pytest.param(
            'def value(keys=("a", "b")):\n    return keys\n',
            'def value(keys=("a", "b")):\n    return keys\n',
            "value",
            id="equal-tuple",
        ),
        pytest.param(
            'KEYS = ("a",)\ndef value(keys=KEYS):\n    return keys\n',
            'OTHER = ("x",)\ndef value(keys=OTHER):\n    return keys\n',
            "value",
            id="non-literal",
        ),
    ],
)
def test_a_function_whose_defaults_match_an_unchanged_preloaded_files_def_keeps_the_files_source(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    other_text: str,
    target: str,
) -> None:
    """A function compiled from other text, with code equal to the unchanged file's, keeps the
    file's source when its defaults match the file's `def`: the same parameters have defaults,
    and each default the file writes as a literal matches that literal. A scalar or a tuple
    matches by value and exact type; a list, a dict or a set, also inside a tuple, by its exact
    type alone. A default the file writes as any other expression, such as a name, may differ,
    since the fingerprint reads it from the live function. Recording the file keeps both the
    module's own function and this one readable, and a stage of either is readable."""
    module, _, other, original_source = _record_preloaded_file_beside_other_text(
        tmp_path / "preloaded.py", monkeypatch, text, other_text, target
    )

    assert loaded_source.getsource(other) == original_source
    assert _stage_outcome(other, module.__name__) == "readable"


@pytest.mark.parametrize(
    ("text", "other_text", "target"),
    [
        pytest.param(
            'def value(keys=["a"]):\n    return keys\n',
            'def value(keys=["b"]):\n    return keys\n',
            "value",
            id="list-differs",
        ),
        pytest.param(
            'def value(keys=(["a"],)):\n    return keys\n',
            'def value(keys=(["b"],)):\n    return keys\n',
            "value",
            id="list-in-tuple",
        ),
        pytest.param(
            'def value(keys={"a": [1]}):\n    return keys\n',
            'def value(keys={"a": [2]}):\n    return keys\n',
            "value",
            id="nested-differs",
        ),
        pytest.param(
            'def value(keys={"a": 1, "b": 2}):\n    return keys\n',
            'def value(keys={"b": 2, "a": 1}):\n    return keys\n',
            "value",
            id="dict-order",
        ),
        pytest.param(
            "def value(keys={1, 2}):\n    return keys\n",
            "def value(keys={1.0, 2}):\n    return keys\n",
            "value",
            id="set-member-type",
        ),
    ],
)
def test_a_function_with_other_container_defaults_keeps_an_unchanged_preloaded_files_source(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    other_text: str,
    target: str,
) -> None:
    """A list, dict or set default the file writes as a literal is compared by its exact type
    alone, also inside a tuple, since a preloaded module's own function may fill such a default
    (a memo, a registry) before Pivot records the file. So a function compiled from other text,
    with code equal to the unchanged file's and a container default that differs from the file's
    literal in its items, in a dict's item order or in a set member's type, keeps the file's
    source, and its stage is readable. The fingerprint compares that default with the file's
    literal and records it by value, so the stage's manifest differs from that of the module's
    own function, whose default equals the literal and records nothing."""
    module, original, other, original_source = _record_preloaded_file_beside_other_text(
        tmp_path / "preloaded.py", monkeypatch, text, other_text, target
    )
    key = f"default:{module.__name__}.{target}.keys"

    assert loaded_source.getsource(other) == original_source
    assert _stage_outcome(other, module.__name__) == "readable"
    original_manifest = fingerprint.get_stage_fingerprint(original)
    other_manifest = fingerprint.get_stage_fingerprint(other)
    assert key not in original_manifest, "a default equal to its literal records nothing"
    assert key in other_manifest, "a default unlike its literal is recorded by value"
    assert other_manifest != original_manifest


_OTHER_TEXT_DEFAULTS = [
    pytest.param(
        "def value(x=1):\n    return x\n",
        "def value(x=2):\n    return x\n",
        "x",
        id="scalar-defaults",
    ),
    pytest.param(
        'def value(keys=["a"]):\n    return keys\n',
        'def value(keys=["b"]):\n    return keys\n',
        "keys",
        id="literal-beside-recorded",
    ),
]


def _stage_reaching_both_texts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str, other_text: str
) -> tuple[types.ModuleType, Callable[[], object]]:
    """The module of a preloaded file whose namespace also holds `value` compiled from
    `other_text`, and a stage that reaches the file's `value` and the other one."""
    module, original, other, _ = _record_preloaded_file_beside_other_text(
        tmp_path / "preloaded.py", monkeypatch, text, other_text, "value"
    )
    vars(source_races.bridge(monkeypatch)).update(FILES=original, OTHER=other)
    stage = source_races.load_stage(
        tmp_path,
        monkeypatch,
        b"from reload_bridge import FILES, OTHER\n\n\ndef stage():\n    return FILES(), OTHER()\n",
    )
    return module, stage


@pytest.mark.parametrize(("text", "other_text", "entry"), _OTHER_TEXT_DEFAULTS)
def test_a_stage_reaching_a_preloaded_files_function_and_other_text_with_another_default_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str, other_text: str, entry: str
) -> None:
    """The file's own function and one compiled from other text under its file name and first
    line take one manifest key and claim one definition. A stage that reaches both, whose
    defaults differ, is refused, as any two objects under one key whose values differ are; the
    error names the one place both claim and gives the fix for objects of one definition."""
    module, stage = _stage_reaching_both_texts(tmp_path, monkeypatch, text, other_text)
    name = f"{module.__name__}.value"
    place = f"{tmp_path / 'preloaded.py'}:1"
    default = f"the default of parameter '{entry}'"

    with pytest.raises(exceptions.StageDefinitionError) as raised:
        source_races.fingerprint_stage(stage)

    assert str(raised.value) == (
        f"Stage 'reload/stage': 2 objects under the manifest key 'func:{name}' differ in entry "
        + f"'default:{name}.{entry}':\n"
        + f"- {place}: function {name}, reached through global 'FILES' -> {default}\n"
        + f"- {place}: function {name}, reached through global 'OTHER' -> {default}\n"
        + "Pivot records one value under a key, so a change to another object's value could "
        + "leave the stage cached with its old output.\n"
        + f"The 2 objects claim one definition, {place}.\n"
        + "Fix: give each object a definition of its own, or move the value into the stage's "
        + "StageParams.\n"
        + "Making the values equal is no fix, by setting them or by binding one object to the "
        + "other: a lock or a run cache that an earlier Pivot wrote holds one object's value, "
        + "so an output made with the old values could come back.\n"
        + "To suppress: set core.unsafe_fingerprinting=true or PIVOT_UNSAFE_FINGERPRINTING=1"
    )


@pytest.mark.parametrize(("text", "other_text", "entry"), _OTHER_TEXT_DEFAULTS)
def test_a_stage_reaching_a_preloaded_files_function_and_other_text_warns_under_unsafe_fingerprinting(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    text: str,
    other_text: str,
    entry: str,
) -> None:
    """Under `core.unsafe_fingerprinting` the same stage is fingerprinted and its refusal is a
    warning: building the error raises nothing of its own."""
    module, stage = _stage_reaching_both_texts(tmp_path, monkeypatch, text, other_text)
    monkeypatch.setenv("PIVOT_UNSAFE_FINGERPRINTING", "1")

    with caplog.at_level(logging.WARNING):
        source_races.fingerprint_stage(stage)

    refusal = f"differ in entry 'default:{module.__name__}.value.{entry}'"
    assert any(refusal in record.getMessage() for record in caplog.records), caplog.text


@pytest.mark.parametrize(("text", "other_text", "entry"), _OTHER_TEXT_DEFAULTS)
def test_a_preloaded_files_function_and_other_text_given_a_definition_of_its_own_are_fingerprinted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str, other_text: str, entry: str
) -> None:
    """The fix the refusal above gives fits it: with the other text's function given a definition
    of its own in the file, under a name of its own, the stage that reaches both functions is
    fingerprinted, and each has a key of its own."""
    refused = tmp_path / "refused"
    refused.mkdir()
    _, refused_stage = _stage_reaching_both_texts(refused, monkeypatch, text, other_text)
    with pytest.raises(exceptions.StageDefinitionError) as raised:
        source_races.fingerprint_stage(refused_stage)
    own_definition = (
        "\nFix: give each object a definition of its own, or move the value into the stage's "
        + "StageParams.\n"
    )
    assert own_definition in str(raised.value)
    fixed = tmp_path / "fixed"
    fixed.mkdir()
    path = fixed / "preloaded.py"
    path.write_bytes((text + "\n\n" + other_text.replace("def value(", "def value2(")).encode())
    module = helpers.import_before_recorder(path, monkeypatch)
    _started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    vars(source_races.bridge(monkeypatch)).update(FILES=module.value, OTHER=module.value2)
    stage = source_races.load_stage(
        fixed,
        monkeypatch,
        b"from reload_bridge import FILES, OTHER\n\n\ndef stage():\n    return FILES(), OTHER()\n",
    )

    manifest = source_races.fingerprint_stage(stage).manifest

    assert {f"func:{module.__name__}.value", f"func:{module.__name__}.value2"} <= manifest.keys()
    if entry == "x":
        assert {f"default:{module.__name__}.{name}.x" for name in ("value", "value2")} <= (
            manifest.keys()
        )


@pytest.mark.parametrize(
    ("text", "name", "argument", "parameter"),
    [
        pytest.param(
            "def lookup(key, _cache={}):\n    _cache[key] = key.upper()\n    return _cache[key]\n",
            "lookup",
            "a",
            "_cache",
            id="memo-dict",
        ),
        pytest.param(
            "def register(fn, _registry=[]):\n    _registry.append(fn)\n    return fn\n",
            "register",
            len,
            "_registry",
            id="registry-list",
        ),
    ],
)
def test_a_preloaded_modules_own_function_that_filled_its_container_default_keeps_its_source(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    name: str,
    argument: object,
    parameter: str,
) -> None:
    """A module imported before Pivot's recorder may call its own function before Pivot records
    the file, filling the function's list or dict default (a memo, a registry). The function
    keeps the file's `def` as its source, its stage is readable, and the fingerprint records the
    filled default by value."""
    path = tmp_path / "preloaded.py"
    path.write_bytes(text.encode())
    module = helpers.import_before_recorder(path, monkeypatch)
    function: types.FunctionType = getattr(module, name)
    function(argument)
    _started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    path.write_text('EDITED = "after the record"\n')

    assert loaded_source.digests()[module.__name__] == _text(path, text.encode())
    assert loaded_source.getsource(function) == text
    assert _stage_outcome(function, module.__name__) == "readable"
    manifest = fingerprint.get_stage_fingerprint(function)
    key = f"default:{module.__name__}.{name}.{parameter}"
    assert key in manifest, "the filled default is recorded by value"


@pytest.mark.parametrize(
    ("text", "other_text", "target"),
    [
        pytest.param(
            'def value(keys=("a", "b")):\n    return keys\n',
            'def value(keys=("x", "y", "z")):\n    return keys\n',
            "value",
            id="tuple-differs",
        ),
        pytest.param(
            'def value(*, keys=("a", "b")):\n    return keys\n',
            'def value(*, keys=("x",)):\n    return keys\n',
            "value",
            id="kwonly-differs",
        ),
        pytest.param(
            "def value(keys=(1,)):\n    return keys\n",
            "def value(keys=(True,)):\n    return keys\n",
            "value",
            id="type-differs",
        ),
        pytest.param(
            "def value(keys=(0.0,)):\n    return keys\n",
            "def value(keys=(-0.0,)):\n    return keys\n",
            "value",
            id="float-sign",
        ),
        pytest.param(
            "def value(limit=3):\n    return limit\n",
            "def value(limit=4):\n    return limit\n",
            "value",
            id="scalar-differs",
        ),
        pytest.param(
            'def value(keys=("a",)):\n    return keys\n',
            "def value(keys):\n    return keys\n",
            "value",
            id="default-missing",
        ),
        pytest.param(
            'def value(a, keys=("a",)):\n    return keys\n',
            'def value(a=1, keys=("a",)):\n    return keys\n',
            "value",
            id="extra-default",
        ),
        pytest.param(
            'class Box:\n    def value(self, keys=("a", "b")):\n        return keys\n',
            'class Box:\n    def value(self, keys=("x",)):\n        return keys\n',
            "Box.value",
            id="method-differs",
        ),
        pytest.param(
            'def value(keys=["a"]):\n    return keys\n',
            'def value(keys=("a",)):\n    return keys\n',
            "value",
            id="container-type-differs",
        ),
        pytest.param(
            'def value(keys=(["a"],)):\n    return keys\n',
            'def value(keys=("a",)):\n    return keys\n',
            "value",
            id="container-in-tuple-type-differs",
        ),
    ],
)
def test_an_unchanged_preloaded_file_does_not_authorize_a_function_with_other_defaults(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    other_text: str,
    target: str,
) -> None:
    """A `def` computes its defaults outside its code object, so a function compiled from other
    text can have code equal to the unchanged file's and still carry other defaults. Recording
    the file leaves such a function unreadable when a parameter has a default the file's `def`
    lacks, or lacks one the `def` gives, or when a default the file writes as a literal differs
    from that literal in value, in a float's sign or in type at any level, where a list, a dict
    or a set counts by its exact type alone. Here the function carries no list, dict or set
    default, so a stage that uses it reruns; the module's own function keeps the file's source
    either way."""
    module, _, other, _ = _record_preloaded_file_beside_other_text(
        tmp_path / "preloaded.py", monkeypatch, text, other_text, target
    )

    with pytest.raises(OSError):
        loaded_source.getsource(other)
    assert _stage_outcome(other, module.__name__) == "unreadable"


def test_a_list_default_of_a_function_the_preloaded_file_does_not_authorize_refuses_its_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A function compiled from other text, with code equal to the unchanged file's and a list
    default where the file's `def` writes a tuple, is unreadable. With no source, the fingerprint
    has no literal to compare that list with and takes it as a captured non-scalar value, so a
    stage that uses the function is refused with a `StageDefinitionError` instead of rerun."""
    _, _, other, _ = _record_preloaded_file_beside_other_text(
        tmp_path / "preloaded.py",
        monkeypatch,
        'def value(keys=("a",)):\n    return keys\n',
        'def value(keys=["a"]):\n    return keys\n',
        "value",
    )

    with pytest.raises(OSError):
        loaded_source.getsource(other)
    with pytest.raises(exceptions.StageDefinitionError, match="parameter 'keys'"):
        fingerprint.get_stage_fingerprint(other)


def test_a_module_whose_file_changed_since_the_process_started_is_unreadable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The file was written after this process started, as an edit during a run's startup is, so
    Pivot cannot show the module holds the file's code: it is unreadable, a stage that uses it is
    never reused, and the reason is logged once per process, not once per stage. The start is
    read as Pivot reads it where the wall clock has not stepped back since its import, which a
    step of this host's clock would otherwise widen past the write."""
    path = tmp_path / "preloaded.py"
    path.write_text('def value():\n    return "v1"\n')
    module = helpers.import_before_recorder(path, monkeypatch)
    name = module.__name__
    started = loaded_source._process_start_ns()
    assert started is not None
    _start_at(monkeypatch, started.earliest)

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


_ProxyLoader = source_races.ProxyLoader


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


_ServingFinder = source_races.ServingFinder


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
    module = helpers.import_before_recorder(path, monkeypatch)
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
    _start_at(monkeypatch, started)
    py_compile.compile(str(path), invalidation_mode=mode)
    module = helpers.import_before_recorder(path, monkeypatch)

    loaded_source.record_unseen_modules()

    assert loaded_source.digests()[module.__name__] == (
        _text(path, data) if trusted else f"{path.resolve()}\0\0{_unseen(_BYTECODE_CHANGED)}"
    )


_BYTECODE_CHANGED = "its bytecode file changed less than 2 s before this process started, or since"


def test_bytecode_changed_just_before_the_start_is_not_said_to_change_after_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bytecode beside `stale.py` was compiled from an older text of it and written again
    0.5 s before the process started, while the source stayed unchanged for longer: CPython
    rejects that bytecode, but Pivot cannot show the import saw no other file there. The reason
    says the bytecode changed less than 2 s before the start, or since, not that it changed
    after the start."""
    path = tmp_path / "stale.py"
    path.write_bytes(b'def value():\n    return "old"\n')
    py_compile.compile(str(path))
    cached = pathlib.Path(importlib.util.cache_from_source(str(path)))
    data = b'def value():\n    return "current, longer"\n'
    path.write_bytes(data)
    time.sleep(loaded_source._CHANGE_TIME_SLACK_NS / 1e9)
    cached.write_bytes(cached.read_bytes())
    written = cached.stat().st_ctime_ns
    _start_at(monkeypatch, written + 500_000_000)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    module = helpers.import_before_recorder(path, monkeypatch)

    loaded_source.record_unseen_modules()

    assert _reason(module.__name__) == _unseen(_BYTECODE_CHANGED)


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
    _start_at(monkeypatch, started)
    pathlib.Path(importlib.util.cache_from_source(str(removed))).unlink()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    kept_module = helpers.import_before_recorder(kept, monkeypatch)
    removed_module = helpers.import_before_recorder(removed, monkeypatch)

    loaded_source.record_unseen_modules()

    assert loaded_source.digests()[kept_module.__name__] == _text(kept, b"VALUE = 1\n")
    assert _reason(removed_module.__name__) == _unseen(
        "its bytecode directory changed less than 2 s before this process started, or since"
    )


def test_prune_forgets_what_record_unseen_modules_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module no recorder saw compile is judged at each discovery: the end of an import
    session forgets its record, though the module stays loaded."""
    path = tmp_path / "preloaded.py"
    path.write_text("VALUE = 1\n")
    module = helpers.import_before_recorder(path, monkeypatch)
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
            + "started = loaded_source._process_start_ns()\n"
            + "print(now, started.earliest, started.latest)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    now, earliest, latest = (int(field) for field in done.stdout.split())

    assert before - loaded_source._CHANGE_TIME_SLACK_NS <= earliest <= latest <= now


def test_a_forward_clock_step_after_an_edit_cannot_show_the_edit_came_before_the_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The module was imported when the process started and its file was edited 0.1 s later;
    then the wall clock stepped 1.9 s forward (an NTP step), which moves a start computed from the
    wall clock 1.9 s later, past the edit. The edit's change time is then inside the 2 s margin
    before that start, so the file is not trusted: the module holds v1, the file v2, the record is
    not the file's bytes, and its reason says only what the change time shows, too close to the
    start to tell whether the edit came before it or while the process ran."""
    path = tmp_path / "stepped.py"
    path.write_text('def value():\n    return "v1"\n')
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    module = helpers.import_before_recorder(path, monkeypatch)
    path.write_text('def value():\n    return "v2, edited"\n')
    edited = max(path.stat().st_ctime_ns, path.lstat().st_ctime_ns)
    started = edited - 100_000_000 + 1_900_000_000
    _start_at(monkeypatch, started)

    loaded_source.record_unseen_modules()

    assert module.value() == "v1"
    assert _reason(module.__name__) == _unseen(loaded_source._CHANGED_BEFORE_START)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the boot clock")
@pytest.mark.parametrize(
    ("step_s", "earliest_s", "latest_s"),
    [(5, 5, 5), (-5, 0, -5)],
    ids=["forward-step", "backward-step"],
)
def test_a_step_of_the_wall_clock_after_import_never_moves_the_earliest_start_later(
    monkeypatch: pytest.MonkeyPatch, step_s: int, earliest_s: int, latest_s: int
) -> None:
    """The start is the boot's wall-clock time plus the time from boot to the start. A forward
    step of the wall clock after Pivot was imported would move it later by the step, so an edit
    made before the step could read as older than the start: both bounds keep the boot's
    wall-clock time as it was at import. A backward step moves the earliest bound before the
    start the import read, by the step, so an edit stamped after the step reads as after the
    start, and leaves the latest bound where the import read it, so an edit stamped before the
    step just before the start reads as at the start. Each is how much earlier than with no step
    the bound is, both from one reading of the clocks."""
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
    assert (started.earliest - stepped.earliest, started.latest - stepped.latest) == (
        earliest_s * 1_000_000_000,
        latest_s * 1_000_000_000,
    ), (started, stepped)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the boot clock")
def test_a_backward_step_after_the_start_is_read_leaves_an_edit_after_the_start_after_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file is edited after this process started; the wall clock then steps back, past the
    edit, after Pivot read the start for its judgement of the modules no recorder saw and before
    it judges this one. The edit's change time is past the start as read, so its reason says it
    changed after the start: the start's bounds come from one reading of the clocks, and the step
    after that reading moves neither."""
    path = tmp_path / "edited.py"
    path.write_text('def value():\n    return "v1"\n')
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    module = helpers.import_before_recorder(path, monkeypatch)
    edited = max(path.stat().st_ctime_ns, path.lstat().st_ctime_ns)
    back = edited - int(psutil.Process().create_time() * 1_000_000_000) + 1_000_000_000
    read_start = loaded_source._process_start_ns
    real_time_ns = time.time_ns

    def read_then_step_back() -> object:
        started = read_start()
        monkeypatch.setattr(time, "time_ns", lambda: real_time_ns() - back)
        return started

    monkeypatch.setattr(loaded_source, "_process_start_ns", read_then_step_back)

    loaded_source.record_unseen_modules()

    assert _reason(module.__name__) == _unseen(loaded_source._CHANGED_AFTER_START)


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
            f"import os, pathlib, sys, time\nsys.path.insert(0, {str(tmp_path)!r})\n"
            # The change time must fall a clock tick past the start Pivot reads, which can be a tick
            # early, and the kernel's coarse clock can stamp it up to a tick before the write.
            + f"time.sleep({2 * loaded_source._START_TICK_NS / 1e9})\n"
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
            "declared_code_files": (),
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
    _ownership_order(tmp_path, monkeypatch, "O3", publisher, check_before_publish=True)


@pytest.mark.parametrize("publisher", ["record", "record_loaded_module", "unreadable"])
def test_unseen_scan_preserves_an_existing_recorder_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, publisher: str
) -> None:
    _ownership_order(tmp_path, monkeypatch, "O4", publisher)


def _ownership_order(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    order: str,
    publisher: str,
    *,
    check_before_publish: bool = False,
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
        if check_before_publish:
            assert module.__name__ in loaded_source.snapshot().unseen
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
    with monkeypatch.context() as patch:
        patch.setattr(loaded_source, "record", gate.record)
        gate.launch()
        try:
            if consumer == "coordinator-worker-snapshot":
                loaded_source.record_user_modules()
                gate.original_scan()
                snapshot = loaded_source.digests_for_workers()
                assert name not in snapshot
                assert loaded_source.stage_records()[1] is None
            else:
                assert worker._untrusted_modules(
                    _stage_info(stage.stage, initial),
                    {},
                    frozenset(),
                    worker._StageImports(covered=frozenset(), added_in_window={name}),
                    tmp_path,
                ) == ([], [])
            assert name not in loaded_source.digests()
            assert name not in loaded_source.snapshot().unseen
            assert name not in loaded_source.snapshot().objects
        finally:
            gate.release.set()
            assert gate.importing is not None
            module = gate.importing.join()
    token, records = loaded_source.stage_records()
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

    vars(bridge)["pause"] = pause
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
            assert name not in loaded_source.snapshot().unseen
        else:
            assert name in loaded_source.snapshot().unseen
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
    module = helpers.import_before_recorder(path, monkeypatch)
    reached = threading.Event()
    release = threading.Event()
    attempted = threading.Event()
    pruning_thread = list[int]()
    real_module_file = loaded_source._module_file

    def module_file(candidate: types.ModuleType) -> str | None:
        result = real_module_file(candidate)
        if candidate is module and threading.get_ident() in pruning_thread:
            reached.set()
            source_races.wait(release)
        return result

    monkeypatch.setattr(loaded_source, "_module_file", module_file)
    _started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    assert module.__name__ in loaded_source.snapshot().unseen
    assert loaded_source.getsource(module.value) == source_races.SOURCE.decode()

    def prune() -> None:
        pruning_thread.append(threading.get_ident())
        loaded_source.prune()

    def publish() -> None:
        attempted.set()
        discovery._ProjectSourceLoader(module.__name__, str(path)).exec_module(module)

    writing = source_races.Call(publish)
    pruning = source_races.Call(prune).start()
    try:
        source_races.wait(reached)
        writing.start()
        source_races.wait(attempted)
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
            assert name not in loaded_source.snapshot().unseen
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
        case _:
            raise AssertionError(resident)
    loaded_source.prune()
    assert name not in loaded_source.digests()
    assert loaded_source.digest(str(path)) is None
    assert str(path) not in linecache.cache
    assert name not in loaded_source.snapshot().unseen
    if resident == "no-source-file":
        loaded_source.record_modules([name])
        loaded_source.record_unseen_modules()
        assert name not in loaded_source.digests()
    path.write_bytes(source_races.EDITED)
    assert loaded_source.changed_files(old_snapshot, disk.DISK) == [str(path)]
    assert loaded_source.check_stage({}, (), {name}, "", None) == ([], [])
    assert loaded_source.token() == loaded_source._token_of(loaded_source.digests())


def test_a_snapshot_file_with_no_record_that_became_a_fifo_is_changed_without_waiting(
    tmp_path: pathlib.Path,
) -> None:
    """A pipeline's snapshot names a file this process holds no record of, which `changed_files`
    reads from the disk. A FIFO there is refused at once and counted changed, where a plain open
    would wait for a writer."""
    path = tmp_path / "gone.py"
    os.mkfifo(path)
    assert loaded_source.digest(str(path)) is None

    changed = helpers.call_without_waiting(
        lambda: loaded_source.changed_files(frozenset({(str(path), "0" * 16)}), disk.DISK),
        lambda: helpers.free_fifo(path),
        timeout=10,
    )

    assert changed == [str(path)]


@pytest.mark.parametrize("replacement", ["absent", "not-module", "same-path", "other-path"])
def test_an_admitted_scan_cannot_claim_a_replaced_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    path = tmp_path / "stale_candidate.py"
    path.write_bytes(source_races.SOURCE)
    old = helpers.import_before_recorder(path, monkeypatch)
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
        assert old.__name__ not in loaded_source.snapshot().unseen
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
) -> None:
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
            loaded_source.record(str(path), name, source_races.SOURCE)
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
            spec.loader = cast("importlib.abc.Loader", cast("object", foreign()))
        case "discovery-missing":
            monkeypatch.delitem(sys.modules, "pivot.discovery")
        case "loader-missing":
            spec.loader = None
            module.__loader__ = None
        case "pending":
            pass
        case _:
            raise AssertionError(state)
    if scanner == "record_modules":
        loaded_source.record_modules([name])
    else:
        loaded_source.record_unseen_modules()
    if state == "pending":
        assert name not in loaded_source.digests()
        assert name not in loaded_source.snapshot().objects
        code = loader.get_code(name)
        assert code is not None
        assert "__builtins__" not in vars(module), sys.version
        exec(code, vars(module))
        assert "__builtins__" in vars(module), sys.version
        loaded_source.record_loaded_module(module, source_races.SOURCE)
        path.write_bytes(source_races.EDITED)
        source_races.assert_owned(module, source_races.SOURCE)
    elif state == "recorded":
        assert loaded_source.digests()[name] == _text(path, source_races.SOURCE)
    elif scanner == "record_unseen_modules":
        assert loaded_source.digest(str(path)) is None
        assert loaded_source.digests()[name].split("\0")[1] == ""
        assert name in loaded_source.snapshot().unseen
        assert loaded_source.check_stage({}, (), {name}, "", None) == ([], [name])
    else:
        assert name not in loaded_source.digests()
        assert name not in loaded_source.snapshot().objects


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
    assert name not in loaded_source.snapshot().unseen
    assert name not in loaded_source.snapshot().objects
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
        replacement_path.write_bytes(b"def value():\n    return 2\n")
        discovery._ProjectSourceLoader(module.__name__, str(replacement_path)).exec_module(module)

    monkeypatch.setattr(loaded_source, "_token_of", paused_hash)
    reading = source_races.Call(read).start()
    try:
        source_races.wait(hashing)
        writing = source_races.Call(publish).start()
        source_races.wait(attempted)
        writing.join()
    finally:
        release.set()
    reading.join()
    writing.join()
    records = loaded_source.digests()
    assert records[module.__name__] == _text(replacement_path, b"def value():\n    return 2\n")
    assert loaded_source.digest(str(tmp_path / "token.py")) is None
    assert loaded_source.token() == original(records)
    token, sent = loaded_source.stage_records()
    assert sent == records
    assert token == original(records)
    assert loaded_source.digests_for_workers() == records
    assert loaded_source.stage_records() == (original(records), None)
    replacement_path.write_bytes(source_races.EDITED)
    source_races.assert_owned(
        module, b"def value():\n    return 2\n", source="def value():\n    return 2\n", value=2
    )


@final
class _ReentrantFinalizerModule(types.ModuleType):
    def __init__(
        self,
        name: str,
        target_name: str,
        finalized: list[str],
        finished: threading.Event,
    ) -> None:
        super().__init__(name)
        self.target_name = target_name
        self.finalized = finalized
        self.finished = finished

    def __del__(self) -> None:
        self.finalized.append(self.target_name)
        loaded_source.digests()
        loaded_source.token()
        module = importlib.import_module(self.target_name)
        filename = module.__file__
        assert filename is not None
        loaded_source.record(filename, module.__name__, source_races.SOURCE)
        self.finished.set()


def _reentrant_source_finalizers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    finalized = list[str]()
    targets = list[tuple[str, threading.Event]]()
    replacements = list[tuple[str, pathlib.Path, types.ModuleType]]()
    # Two owners in one scanner call catch a retained loop local dropped during publication.
    for index in range(2):
        target_path = tmp_path / f"finalizer_record_{uuid.uuid4().hex}.py"
        target_path.write_bytes(source_races.SOURCE)
        target_name = target_path.stem
        monkeypatch.setitem(sys.modules, target_name, types.ModuleType(target_name))
        monkeypatch.delitem(sys.modules, target_name)
        finished = threading.Event()
        targets.append((target_name, finished))

        name = f"finalizer_owner_{uuid.uuid4().hex}"
        old_path = tmp_path / f"old_owner_{index}.py"
        old_path.write_bytes(source_races.SOURCE)
        old = _ReentrantFinalizerModule(name, target_name, finalized, finished)
        old.__file__ = str(old_path)
        exec(compile(source_races.SOURCE, str(old_path), "exec"), vars(old))
        # Let monkeypatch restore the key without retaining the owner being finalized.
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        sys.modules[name] = old
        loaded_source.record_loaded_module(old, source_races.SOURCE)
        path = old_path if writer == "same-file-transfer" else tmp_path / f"new_owner_{index}.py"
        path.write_bytes(source_races.SOURCE)
        replacement = types.ModuleType(name)
        match writer:
            case "record-modules-no-file" | "record-unseen-no-file":
                pass
            case "provisional":
                loader = discovery._RecordingLoader(
                    importlib.machinery.SourceFileLoader(name, str(path))
                )
                spec = importlib.util.spec_from_file_location(name, path, loader=loader)
                assert spec is not None
                replacement = importlib.util.module_from_spec(spec)
            case "fallback":
                replacement = _import_with(
                    name, importlib.machinery.SourceFileLoader(name, str(path)), str(path)
                )
            case _:
                replacement.__file__ = str(path)
        if writer in ("record-without-module", "record-nonresident-module", "prune"):
            del sys.modules[name]
        else:
            sys.modules[name] = replacement
        replacements.append((name, path, replacement))
        del old
    assert finalized == [], "the record map must hold each owner's last reference"
    _started_now(monkeypatch)
    monkeypatch.syspath_prepend(str(tmp_path))
    discovery.install_user_code_loader(str(tmp_path))

    def publish() -> None:
        match writer:
            case "record" | "record-without-module":
                for name, path, _ in replacements:
                    loaded_source.record(str(path), name, source_races.SOURCE)
            case "record-loaded-module" | "record-nonresident-module":
                for _, _, module in replacements:
                    loaded_source.record_loaded_module(module, source_races.SOURCE)
            case "record-modules-no-file" | "same-file-transfer" | "provisional":
                loaded_source.record_modules(name for name, _, _ in replacements)
            case "record-unseen-no-file" | "fallback":
                loaded_source.record_unseen_modules()
            case "prune":
                loaded_source.prune()
            case _:
                raise AssertionError(writer)

    source_races.Call(publish).start().join()
    for _, finished in targets:
        source_races.wait(finished)
    assert set(finalized) == {name for name, _ in targets}, "each displaced owner must finalize"
    for target_name, _ in targets:
        imported = sys.modules[target_name]
        assert isinstance(imported, types.ModuleType)
        filename = imported.__file__
        assert filename is not None
        pathlib.Path(filename).write_bytes(source_races.EDITED)
        source_races.assert_owned(imported, source_races.SOURCE)


@pytest.mark.parametrize(
    "writer",
    [
        "record",
        "record-loaded-module",
        "record-without-module",
        "record-nonresident-module",
        "provisional",
        "fallback",
        "record-modules-no-file",
        "record-unseen-no-file",
        "same-file-transfer",
        "prune",
    ],
)
def test_source_owner_finalizers_can_reenter_reads_and_recording(
    tmp_path: pathlib.Path, writer: str
) -> None:
    program = (
        f"import sys\nsys.path[:] = {sys.path!r}\n"
        "import pathlib, pytest\n"
        "from tests.fingerprint import test_loaded_source\n"
        "with pytest.MonkeyPatch.context() as patch:\n"
        "    test_loaded_source._reentrant_source_finalizers("
        f"pathlib.Path({str(tmp_path)!r}), patch, {writer!r})\n"
        "print('reentrant-finalizers-complete')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=90, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stderr == "", done.stderr
    assert done.stdout.strip() == "reentrant-finalizers-complete"


@final
class _CyclicSourceFinalizer:
    def __init__(self, name: str, same_thread: list[bool], finished: threading.Event) -> None:
        self.name = name
        self.same_thread = same_thread
        self.finished = finished
        self.collecting_thread = threading.get_ident()
        self.cycle: _CyclicSourceFinalizer | None = self

    def __del__(self) -> None:
        self.same_thread.append(threading.get_ident() == self.collecting_thread)
        module = importlib.import_module(self.name)
        assert loaded_source.getsource(module.value) == source_races.SOURCE.decode()
        loaded_source.token()
        self.finished.set()


def _cyclic_source_recording(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, wrapped: bool
) -> None:
    outer = _load(tmp_path / "gc_outer.py", source_races.SOURCE.decode(), monkeypatch)
    helper = tmp_path / f"gc_reentrant_{uuid.uuid4().hex}.py"
    helper.write_bytes(source_races.SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, helper.stem, types.ModuleType(helper.stem))
    monkeypatch.delitem(sys.modules, helper.stem)
    discovery.install_user_code_loader(str(tmp_path))
    if wrapped:
        discovery._uninstall_module_recorder()
        monkeypatch.setattr(sys, "meta_path", [_ChainFinder(helper.stem), *sys.meta_path])
        discovery._install_module_recorder()
    before = loaded_source.digests()
    same_thread = list[bool]()
    finished = threading.Event()
    armed = False

    def observe(frame: types.FrameType, event: str, arg: object) -> None:
        nonlocal armed
        if armed or event != "call" or frame.f_code is not loaded_source._token_of.__code__:
            return
        armed = True
        # Collect the unreachable cycle at this real boundary, including serialization cache hits.
        cycle = _CyclicSourceFinalizer(helper.stem, same_thread, finished)
        del cycle
        gc.collect()

    with source_races._collector_restored():
        sent = source_races._profiled(observe, loaded_source.digests_for_workers)
        source_races.wait(finished)
    assert same_thread == [True], "cyclic GC did not finalize on the interrupted reader's thread"
    assert sent == before
    records = loaded_source.digests()
    assert records[helper.stem] == _text(helper, source_races.SOURCE)
    assert loaded_source.token() == loaded_source._token_of(records)
    assert loaded_source.stage_records() == (loaded_source._token_of(records), records)
    helper.write_bytes(source_races.EDITED)
    (tmp_path / "gc_outer.py").write_bytes(source_races.EDITED)
    source_races.assert_owned(outer, source_races.SOURCE)
    imported = sys.modules[helper.stem]
    assert isinstance(imported, types.ModuleType)
    source_races.assert_owned(imported, source_races.SOURCE)


@pytest.mark.parametrize(
    "wrapped", [pytest.param(False, id="project"), pytest.param(True, id="wrapped-project")]
)
def test_cyclic_gc_finalizers_can_reenter_source_recording(
    tmp_path: pathlib.Path, wrapped: bool
) -> None:
    program = (
        f"import sys\nsys.path[:] = {sys.path!r}\n"
        "import pathlib, pytest\n"
        "from tests.fingerprint import test_loaded_source\n"
        "with pytest.MonkeyPatch.context() as patch:\n"
        "    test_loaded_source._cyclic_source_recording("
        f"pathlib.Path({str(tmp_path)!r}), patch, {wrapped!r})\n"
        "print('cyclic-gc-recording-complete')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=90, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stderr == "", done.stderr
    assert done.stdout.strip() == "cyclic-gc-recording-complete"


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


def test_a_forked_child_reads_and_records_source(
    tmp_path: pathlib.Path,
) -> None:
    program = (
        source_races.load_runtime(pathlib.Path(source_races.__file__))
        + f"""
import os, pathlib, signal, threading, types
from pivot import loaded_source
held = threading.Event()
release = threading.Event()
original_hash = loaded_source._token_of
def paused_hash(records):
    held.set()
    _module.wait(release)
    return original_hash(records)
def holder():
    loaded_source.token()
loaded_source._token_of = paused_hash
thread = threading.Thread(target=holder)
thread.start()
_module.wait(held)
pid = os.fork()
if pid == 0:
    loaded_source._token_of = original_hash
    signal.alarm(10)
    loaded_source.digests()
    loaded_source.token()
    name = 'fork_child'
    module = types.ModuleType(name)
    module.__file__ = {str(tmp_path / "child.py")!r}
    sys.modules[name] = module
    exec(compile(_module.SOURCE, module.__file__, 'exec'), vars(module))
    loaded_source.record(module.__file__, name, _module.SOURCE)
    records = loaded_source.digests_for_workers()
    assert records[name] == _module.text(pathlib.Path(module.__file__), _module.SOURCE)
    assert loaded_source.stage_records()[1] is None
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
    module = helpers.import_before_recorder(path, monkeypatch)
    name = module.__name__
    _started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    assert loaded_source.digests()[name] == _text(path, b"")
    assert loaded_source.digest(str(path)) == xxhash.xxh64(b"").hexdigest()
    assert name in loaded_source.snapshot().unseen
    loaded_source.record_loaded_module(module, b"")
    loaded_source.prune()
    assert loaded_source.digests()[name] == _text(path, b"")
    assert name not in loaded_source.snapshot().unseen
    assert loaded_source.check_stage({}, (), {name}, "", None) == ([], [])


def _run_concurrent_snapshot_reader[T](
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    reader: Callable[[], T],
) -> tuple[types.ModuleType, pathlib.Path, pathlib.Path, dict[str, str], T]:
    path = tmp_path / "snapshot.py"
    module = _load(path, source_races.SOURCE.decode(), monkeypatch)
    replacement_path = tmp_path / "snapshot_new.py"
    started_with = loaded_source.digests_for_workers()
    boundary = threading.Event()
    release = threading.Event()
    paused = False

    def observe(frame: types.FrameType, event: str, arg: object) -> None:
        nonlocal paused
        if not paused and event == "return" and frame.f_code is loaded_source._token_of.__code__:
            paused = True
            boundary.set()
            source_races.wait(release)

    def read() -> T:
        try:
            return source_races._profiled(observe, reader)
        finally:
            boundary.set()

    reading = source_races.Call(read).start()
    try:
        source_races.wait(boundary)
        assert paused, "snapshot reader did not pause at its token-construction boundary"
        module.__file__ = str(replacement_path)
        replacement_path.write_bytes(b"def value():\n    return 2\n")
        discovery._ProjectSourceLoader(module.__name__, str(replacement_path)).exec_module(module)
    finally:
        release.set()
    delivered = reading.join()
    current = loaded_source.digests()
    assert current[module.__name__] == _text(replacement_path, b"def value():\n    return 2\n")
    assert loaded_source.digest(str(path)) is None
    return module, replacement_path, path, started_with, delivered


def test_worker_snapshots_describe_one_publication(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, replacement_path, _, started_with, delivered = _run_concurrent_snapshot_reader(
        tmp_path, monkeypatch, loaded_source.digests_for_workers
    )
    current = loaded_source.digests()
    assert delivered in (started_with, current)
    token, stage_records = loaded_source.stage_records()
    assert token == loaded_source._token_of(current)
    assert stage_records == (None if delivered == current else current)
    replacement_path.write_bytes(source_races.EDITED)
    source_races.assert_owned(
        module, b"def value():\n    return 2\n", source="def value():\n    return 2\n", value=2
    )


def test_stage_snapshots_describe_one_publication(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, replacement_path, _, started_with, delivered = _run_concurrent_snapshot_reader(
        tmp_path, monkeypatch, loaded_source.stage_records
    )
    current = loaded_source.digests()
    token, stage_records = delivered
    described = started_with if stage_records is None else stage_records
    assert described in (started_with, current)
    assert token == loaded_source._token_of(described)
    replacement_path.write_bytes(source_races.EDITED)
    source_races.assert_owned(
        module, b"def value():\n    return 2\n", source="def value():\n    return 2\n", value=2
    )


def test_repeated_reloads_without_prune_release_dead_run_bytes_and_markers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publication compacts dead runs into byte-free tombstones and drops dead class markers."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    path = tmp_path / "compacted.py"
    padding = "#" + "x" * 4096 + "\n"
    sources = [
        f"def value() -> int:\n    return {version}\n\n\n"
        + f"class Worker:\n    VERSION = {version}\n{padding}"
        for version in range(5)
    ]
    digests = [xxhash.xxh64(source.encode()).hexdigest() for source in sources]
    module = _load(path, sources[0], monkeypatch)
    name = module.__name__

    for source in sources[1:]:
        path.write_text(source)
        discovery._ProjectSourceLoader(name, str(path)).exec_module(module)
        gc.collect()

    assert module.value() == 4
    assert module.Worker.VERSION == 4
    snapshot = loaded_source.snapshot()
    resolved = str(path.resolve())
    runs = snapshot.runs[resolved]
    tombstone_digests = {run.loaded.digest for run in runs if run.loaded.data is None}
    live_digests = {run.loaded.digest for run in runs if run.loaded.data is not None}
    assert set(digests[:3]).issubset(tombstone_digests), (
        "earlier dead runs should become byte-free tombstones without calling prune()"
    )
    assert digests[-1] in live_digests, "latest run should retain its source bytes"
    assert all(
        not run.codes and not run.classes and not run.lines and not run.shared_lines
        for run in runs
        if run.loaded.data is None
    ), "tombstones should retain no code refs, class refs, or class lines"
    marker_digests = {
        entry.loaded.digest for entry in snapshot.markers.values() if entry.loaded.module == name
    }
    assert not (set(digests[:3]) & marker_digests), (
        "dead class markers should be compacted on publication"
    )
    assert digests[-1] in marker_digests, "latest class marker should remain live"
    assert loaded_source.getsource(module.value) == "def value() -> int:\n    return 4\n"
    assert loaded_source.getsource(module.Worker) == "class Worker:\n    VERSION = 4\n"
    assert loaded_source.modules_without_one_run(
        {str(path), resolved}, resolve=os.path.realpath
    ) == {name}, "compacted tombstones must keep reporting the reloaded module"


# A held module a worker imports from elsewhere, by why it does: the files below the root, each
# text formatted with `taken`, the directory `other` that a worker's `sys.path` puts before the
# library; the modules the program holds, from `program`, the last the one its stage names; and
# the texts its refusal holds, each formatted with the root and `stdlib`, the directory of
# Python's own modules, and the texts it lacks. `startup` is on `PYTHONPATH`, so a
# `sitecustomize` there runs at a worker's startup.
_WORKER_ELSEWHERE = [
    pytest.param(
        {
            "program/vr_su.py": "",
            "other/vr_su.py": "",
            "startup/vr_su.py": "",
            "startup/sitecustomize.py": "import vr_su\n",
        },
        ("vr_su",),
        (
            "module 'vr_su' is {root}/program/vr_su.py in this process, but a worker's "
            + "interpreter imports it at startup (a `.pth` file, `sitecustomize` or "
            + "`usercustomize`) from {root}/startup/vr_su.py",
            "Fix: keep the module that interpreter startup imports out of every stage's output",
        ),
        ("Pivot could not confirm this", "Python's own file loaders"),
        id="imported-at-startup",
    ),
    pytest.param(
        {"program/argparse.py": ""},
        ("argparse",),
        (
            "module 'argparse' is {root}/program/argparse.py in this process, but a worker "
            + "would import {stdlib}/argparse.py",
        ),
        ("at startup", "Pivot could not confirm this", "Python's own file loaders"),
        id="imported-by-the-worker-start-outside-site",
    ),
    pytest.param(
        {
            "program/vr_od/__init__.py": "",
            "program/vr_od/m.py": "",
            "other/vr_od/__init__.py": "import os\n\nos._exit(3)\n",
            "other/vr_od/m.py": "",
        },
        ("vr_od", "vr_od.m"),
        ("but a worker would import {root}/other/vr_od/m.py (Pivot could not confirm this: ",),
        ("at startup", "Python's own file loaders"),
        id="imported-with-no-answer",
    ),
    pytest.param(
        {
            "program/vr_nm/__init__.py": "",
            "program/vr_nm/y.py": "",
            "other/vr_nm/__init__.py": "",
            "other/vr_nm/y.py": "",
            "startup/sitecustomize.py": test_import_origin._NOTED_HOOK,
        },
        ("vr_nm", "vr_nm.y"),
        (
            "but a worker would import {root}/other/vr_nm/y.py (Pivot could not confirm this: "
            + "module 'vr_nm' loads through sitecustomize.OwnData",
            "Fix: load the module each note above names through one of Python's own file loaders",
        ),
        ("at startup",),
        id="loaded-by-a-loader-pivot-cannot-measure",
    ),
]


@pytest.mark.parametrize(("files", "held", "holds", "lacks"), _WORKER_ELSEWHERE)
def test_a_refusal_says_why_a_worker_imports_the_held_module_from_elsewhere(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    held: tuple[str, ...],
    holds: tuple[str, ...],
    lacks: tuple[str, ...],
) -> None:
    """The program holds the modules `held` from `program`, and the interpreter Pivot starts as
    a worker starts confirms that a worker imports the last from elsewhere. One that
    interpreter's site startup imports (a `.pth` file, `sitecustomize` or `usercustomize`) is
    named so, with the fix of keeping it out of every stage's output; one the worker's own start
    imports outside site's startup, as loky's start imports `argparse`, is named as any module a
    worker imports, as is one whose package's import gave no answer; one loaded through a loader
    Pivot cannot measure gets the fix of loading it through Python's own."""
    root = tmp_path.resolve()
    (root / "startup").mkdir()
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.format(taken=str(root / "other")))
    stdlib = os.path.dirname(os.__file__)
    monkeypatch.setenv("PYTHONPATH", str(root / "startup"))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    library = list(sys.path)
    monkeypatch.setattr(sys, "path", [str(root / "program"), *library])
    for name in held:
        monkeypatch.delitem(sys.modules, name, raising=False)
    importlib.invalidate_caches()
    try:
        modules = {name: importlib.import_module(name) for name in held}
        monkeypatch.setattr(loaded_source, "_held", modules)
        monkeypatch.setattr(sys, "path", [str(root / "other"), *library])
        monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
        monkeypatch.setattr(loaded_source, "_confirmed_held", type(loaded_source._confirmed_held)())
        with (
            pytest.raises(exceptions.StageDefinitionError) as raised,
            fingerprint.stage_fingerprint_scope("p/s", None),
        ):
            loaded_source.check_worker_imports({f"module:{held[-1]}": ""}, ())
    finally:
        for name in held:
            sys.modules.pop(name, None)

    message = str(raised.value)
    for text in holds:
        assert text.format(root=root, stdlib=stdlib) in message, message
    for text in lacks:
        assert text not in message, message
