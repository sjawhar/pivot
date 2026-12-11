from __future__ import annotations

import functools
import logging
import os
import pathlib
import re
from typing import TYPE_CHECKING, NamedTuple, cast

import pytest

from pivot import exceptions, project, state_dir
from pivot.config import io as config_io

if TYPE_CHECKING:
    from collections.abc import Callable

    from pivot.config import models

# The error of a refused read is the read's own words: matched whole, or by its start where the
# rest is the YAML parser's or the model's
_WHOLE = ""
_STARTS = ".+"

_NOT_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes mode-0 paths")


@pytest.fixture
def root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A project at the real path of ``tmp_path``, as its state directories resolve it, whose
    config keeps its state in ``previous`` with three workers; ``occupied`` is a file."""
    project_root = tmp_path.resolve()
    (project_root / ".pivot").mkdir()
    (project_root / ".git").mkdir()
    (project_root / "previous").mkdir()
    (project_root / "occupied").write_text("not a directory")
    _helper_config(project_root).write_text("core:\n  max_workers: 3\n  state_dir: previous\n")
    monkeypatch.setattr(project, "_project_root_cache", project_root)
    monkeypatch.chdir(project_root)
    return project_root


def _helper_config(root: pathlib.Path) -> pathlib.Path:
    return root / ".pivot" / "config.yaml"


def _helper_global_config() -> pathlib.Path:
    return pathlib.Path.home() / ".config" / "pivot" / "config.yaml"


def _helper_reload_config() -> None:
    """``config.io.reload_config``, looked up when the test calls it."""
    cast("Callable[[], None]", vars(config_io)["reload_config"])()


def _helper_state_dir_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == state_dir.__name__]


def _helper_write_project(content: bytes, root: pathlib.Path) -> None:
    _helper_config(root).write_bytes(content)


def _helper_make_unreadable(root: pathlib.Path) -> None:
    _helper_config(root).chmod(0)


def _helper_make_directory(root: pathlib.Path) -> None:
    _helper_config(root).unlink()
    _helper_config(root).mkdir()


def _helper_remove_project_config(root: pathlib.Path) -> None:
    _helper_config(root).unlink()


def _helper_write_global(content: bytes, root: pathlib.Path) -> None:
    _helper_global_config().parent.mkdir(parents=True, exist_ok=True)
    _helper_global_config().write_bytes(content)


class _Refusal(NamedTuple):
    """A refused candidate: ``prepare`` writes it into the project at the path given, and the
    refusal reads ``expected`` (with ``{root}``, ``{file}`` and ``{global_file}``), then
    ``rest``."""

    prepare: Callable[[pathlib.Path], None]
    expected: str
    rest: str


_REFUSALS = [
    pytest.param(
        _Refusal(
            functools.partial(_helper_write_project, b"\xff"), "{file} is not valid UTF-8", _WHOLE
        ),
        id="not-utf8",
    ),
    pytest.param(
        _Refusal(
            functools.partial(_helper_write_project, b"core: [\n"),
            "Invalid YAML in {file}: ",
            _STARTS,
        ),
        id="bad-yaml",
    ),
    pytest.param(
        _Refusal(
            functools.partial(_helper_write_project, b"- core\n"),
            "Invalid config in {file}: its top level is not a mapping",
            _WHOLE,
        ),
        id="top-level-list",
    ),
    pytest.param(
        _Refusal(_helper_make_unreadable, "Permission denied reading {file}", _WHOLE),
        marks=_NOT_ROOT,
        id="unreadable",
    ),
    pytest.param(
        _Refusal(
            functools.partial(_helper_write_project, b"core:\n  max_workers: not-a-number\n"),
            "Invalid config core.max_workers in {file}: ",
            _STARTS,
        ),
        id="max-workers",
    ),
    pytest.param(
        _Refusal(
            functools.partial(_helper_write_project, b"core:\n  state_dir: 5\n"),
            "Invalid config core.state_dir in {file}: ",
            _STARTS,
        ),
        id="state-dir-int",
    ),
    pytest.param(
        _Refusal(
            functools.partial(_helper_write_project, b"core:\n  state_dir: occupied\n"),
            "core.state_dir must be a directory: {root}/occupied (core.state_dir in {file})",
            _WHOLE,
        ),
        id="state-dir-file",
    ),
    pytest.param(
        _Refusal(
            functools.partial(_helper_write_project, b'core:\n  state_dir: "bad\\0path"\n'),
            "core.state_dir holds a NUL byte, which no path can: '{root}/bad\\x00path' "
            + "(core.state_dir in {file})",
            _WHOLE,
        ),
        id="state-dir-nul",
    ),
    pytest.param(
        _Refusal(_helper_make_directory, "Error reading {file}: ", _STARTS),
        id="config-is-a-directory",
    ),
    pytest.param(
        _Refusal(
            functools.partial(_helper_write_global, b"core: [\n"),
            "Invalid YAML in {global_file}: ",
            _STARTS,
        ),
        id="global-refused",
    ),
    pytest.param(
        _Refusal(
            functools.partial(
                _helper_write_project, b"core:\n  max_workers: 4\n  state_dir: occupied\n"
            ),
            "core.state_dir must be a directory: {root}/occupied (core.state_dir in {file})",
            _WHOLE,
        ),
        id="merged-good-state-refused",
    ),
]


@pytest.mark.parametrize("refusal", _REFUSALS)
def test_reload_config_keeps_the_last_good_config(
    root: pathlib.Path, refusal: _Refusal, caplog: pytest.LogCaptureFixture
) -> None:
    """A refused candidate raises the read's words and changes no cache of the record: the
    merged config, the state directory and the recorded cache roots stay the last good ones, and
    no state-directory warning (such as a fallback to .pivot) is logged."""
    caplog.set_level(logging.WARNING, logger=state_dir.__name__)
    token = state_dir.begin_invocation(report=True)
    try:
        previous = config_io.get_merged_config()
        assert state_dir.locate_state_dir(root) == root / "previous"
        cache_roots = state_dir.recorded_cache_roots()
        assert cache_roots is not None, "the record keeps cache roots"
        cache_roots[root / "previous" / "cache"] = (root / "previous", True)
        kept_cache_roots = dict(cache_roots)
        refusal.prepare(root)
        expected = refusal.expected.format(
            root=root, file=_helper_config(root), global_file=_helper_global_config()
        )

        with pytest.raises(exceptions.ConfigError) as refused:
            _helper_reload_config()

        assert re.fullmatch(re.escape(expected) + refusal.rest, str(refused.value), re.DOTALL), (
            f"the refusal read {refused.value}"
        )
        assert config_io.get_merged_config() is previous, "the merged config changed"
        assert state_dir.locate_state_dir(root) == root / "previous"
        assert state_dir.recorded_cache_roots() == kept_cache_roots
        assert _helper_state_dir_warnings(caplog) == []
    finally:
        state_dir.end_invocation(token)


@pytest.mark.parametrize(
    ("prepare", "workers", "directory"),
    [
        pytest.param(
            functools.partial(_helper_write_project, b"core:\n  max_workers: 4\n"),
            4,
            ".pivot",
            id="good-to-good",
        ),
        pytest.param(
            functools.partial(
                _helper_write_project, b"core:\n  max_workers: 4\n  state_dir: other\n"
            ),
            4,
            "other",
            id="good-to-new-state-dir",
        ),
        pytest.param(_helper_remove_project_config, -2, ".pivot", id="absent-files"),
        pytest.param(functools.partial(_helper_write_project, b""), -2, ".pivot", id="empty-file"),
    ],
)
def test_reload_config_installs_both_good_reads(
    root: pathlib.Path,
    prepare: Callable[[pathlib.Path], None],
    workers: int,
    directory: str,
) -> None:
    """A good candidate is the record's new merged config and state directory."""
    token = state_dir.begin_invocation(report=True)
    try:
        previous = config_io.get_merged_config()
        assert state_dir.locate_state_dir(root) == root / "previous"
        prepare(root)

        _helper_reload_config()

        assert config_io.get_merged_config() is not previous
        assert config_io.get_merged_config().core.max_workers == workers
        assert state_dir.locate_state_dir(root) == root / directory
    finally:
        state_dir.end_invocation(token)


@pytest.mark.parametrize(
    ("content", "warning"),
    [
        pytest.param(
            "core:\n  state_dir: legacy\n",
            "core.state_dir is not a writable, searchable directory: {root}/legacy "
            + "(core.state_dir in {file}). The state directory cannot be used; "
            + "Pivot uses the default .pivot.",
            marks=_NOT_ROOT,
            id="fallback-052",
        ),
        pytest.param(
            "core:\n  state_dir: ''\n",
            "core.state_dir in {file} must be a path. The state directory is unknown; "
            + "Pivot uses the default .pivot.",
            id="state-dir-empty",
        ),
    ],
)
def test_reload_config_keeps_the_invocations_warning_record(
    root: pathlib.Path, content: str, warning: str, caplog: pytest.LogCaptureFixture
) -> None:
    """An accepted candidate whose state goes to .pivot warns once in one invocation: a second
    reload of the same file warns no more. ``legacy`` holds the writable database and locks of
    a 0.5.2 run in a directory this process cannot write."""
    legacy = root / "legacy"
    (legacy / "state.lmdb").mkdir(parents=True)
    (legacy / "locks").mkdir()
    legacy.chmod(0o555)
    caplog.set_level(logging.WARNING, logger=state_dir.__name__)
    token = state_dir.begin_invocation(report=True)
    try:
        config_io.get_merged_config()
        assert state_dir.locate_state_dir(root) == root / "previous"
        _helper_config(root).write_text(content)

        _helper_reload_config()
        assert state_dir.locate_state_dir(root) == root / ".pivot"
        _helper_reload_config()
        assert state_dir.locate_state_dir(root) == root / ".pivot"

        assert _helper_state_dir_warnings(caplog) == [
            warning.format(root=root, file=_helper_config(root))
        ]
    finally:
        state_dir.end_invocation(token)


def _helper_read_then_replace(
    load: Callable[[pathlib.Path], models.PivotConfig],
    content: bytes,
    mode: int,
    root: pathlib.Path,
) -> models.PivotConfig:
    """The merged read of ``root`` by ``load``, after which the project file holds ``content``
    with ``mode``: the file the resolution read finds is not the one the merged read found."""
    merged = load(root)
    _helper_config(root).write_bytes(content)
    _helper_config(root).chmod(mode)
    return merged


@pytest.mark.parametrize(
    ("content", "mode", "expected"),
    [
        pytest.param(b"\xff", 0o600, "{file} is not valid UTF-8", id="not-utf8"),
        pytest.param(
            b"core: {}\n", 0, "Permission denied reading {file}", marks=_NOT_ROOT, id="unreadable"
        ),
    ],
)
def test_reload_config_keeps_the_last_state_dir_resolution(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    content: bytes,
    mode: int,
    expected: str,
) -> None:
    """read-fails-after-merged-success: the merged read of a good candidate succeeds, then the
    project file's state-directory read is refused. The refusal names the project file, and
    neither the merged config nor any resolution of the record changes."""
    token = state_dir.begin_invocation(report=True)
    try:
        previous = config_io.get_merged_config()
        assert state_dir.locate_state_dir(root) == root / "previous"
        cache_roots = state_dir.recorded_cache_roots()
        assert cache_roots is not None, "the record keeps cache roots"
        cache_roots[root / "previous" / "cache"] = (root / "previous", True)
        kept_cache_roots = dict(cache_roots)
        monkeypatch.setattr(
            config_io,
            "_load_merged_config",
            functools.partial(
                _helper_read_then_replace, config_io._load_merged_config, content, mode
            ),
        )
        _helper_config(root).write_text("core:\n  max_workers: 4\n  state_dir: other\n")

        with pytest.raises(exceptions.ConfigError) as refused:
            _helper_reload_config()

        assert str(refused.value) == expected.format(file=_helper_config(root))
        assert config_io.get_merged_config() is previous, "the merged config changed"
        assert state_dir.locate_state_dir(root) == root / "previous"
        assert state_dir.recorded_cache_roots() == kept_cache_roots
    finally:
        state_dir.end_invocation(token)


def test_reload_config_success_invalidates_dependent_records(
    root: pathlib.Path,
) -> None:
    """success-invalidates-dependent-records: the record holds another project's resolution, an
    empty value's fallback and a cache root. A refused candidate keeps all three; an accepted
    one forgets them, so later lookups read the files again."""
    other = root / "other-project"
    (other / ".pivot").mkdir(parents=True)
    _helper_config(other).write_text("core:\n  state_dir: ''\n")
    token = state_dir.begin_invocation(report=True)
    try:
        config_io.get_merged_config()
        assert state_dir.locate_state_dir(root) == root / "previous"
        assert state_dir.locate_state_dir(other) == other / ".pivot"
        cache_roots = state_dir.recorded_cache_roots()
        assert cache_roots is not None, "the record keeps cache roots"
        cache_roots[other / "old-cache"] = (other / ".pivot", True)
        _helper_config(other).write_text("core:\n  state_dir: replaced\n")
        _helper_config(root).write_text("core: [\n")

        with pytest.raises(exceptions.ConfigError):
            _helper_reload_config()

        assert state_dir.locate_state_dir(root) == root / "previous"
        assert state_dir.locate_state_dir(other) == other / ".pivot"
        assert state_dir.recorded_cache_roots() == {other / "old-cache": (other / ".pivot", True)}

        _helper_config(root).write_text("core:\n  max_workers: 4\n  state_dir: accepted\n")
        _helper_reload_config()

        assert state_dir.locate_state_dir(root) == root / "accepted"
        assert state_dir.locate_state_dir(other) == other / "replaced"
        assert state_dir.recorded_cache_roots() == {}
    finally:
        state_dir.end_invocation(token)


def test_reload_config_outside_a_record_installs_a_good_config(root: pathlib.Path) -> None:
    """no-record-good: with no record, the merged config is the new one and every state-directory
    lookup reads the file again."""
    previous = config_io.get_merged_config()
    assert state_dir.recorded_cache_roots() is None, "a test runs outside any record"
    _helper_config(root).write_text("core:\n  max_workers: 4\n  state_dir: next\n")

    _helper_reload_config()

    assert config_io.get_merged_config() is not previous
    assert config_io.get_merged_config().core.max_workers == 4
    assert state_dir.locate_state_dir(root) == root / "next"
    _helper_config(root).write_text("core:\n  state_dir: latest\n")
    assert state_dir.locate_state_dir(root) == root / "latest"


def test_reload_config_outside_a_record_keeps_the_merged_config_on_a_refusal(
    root: pathlib.Path,
) -> None:
    """no-record-refused: with no record, a refused candidate keeps the last good merged config,
    and a state-directory lookup reads the file again, so it refuses too."""
    previous = config_io.get_merged_config()
    assert state_dir.recorded_cache_roots() is None, "a test runs outside any record"
    _helper_config(root).write_text("core: [\n")

    with pytest.raises(exceptions.ConfigError):
        _helper_reload_config()

    assert config_io.get_merged_config() is previous, "the merged config changed"
    with pytest.raises(exceptions.ConfigError):
        state_dir.locate_state_dir(root)
    _helper_config(root).write_text("core:\n  state_dir: latest\n")
    assert state_dir.locate_state_dir(root) == root / "latest"
