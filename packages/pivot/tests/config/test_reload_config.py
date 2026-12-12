from __future__ import annotations

import errno
import functools
import logging
import os
import pathlib
import re
import stat
from typing import TYPE_CHECKING, NamedTuple

import pytest

from pivot import config_files, exceptions, project, state_dir
from pivot.config import io as config_io

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture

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


def _helper_state_dir_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == state_dir.__name__]


def _helper_write_project(content: bytes, root: pathlib.Path) -> None:
    _helper_config(root).write_bytes(content)


def _helper_make_unreadable(root: pathlib.Path) -> None:
    _helper_config(root).chmod(0)


def _helper_make_project_dir_unsearchable(root: pathlib.Path) -> None:
    _helper_config(root).parent.chmod(0)


def _helper_make_directory(root: pathlib.Path) -> None:
    _helper_config(root).unlink()
    _helper_config(root).mkdir()


def _helper_remove_project_config(root: pathlib.Path) -> None:
    _helper_config(root).unlink()


def _helper_write_global(content: bytes, root: pathlib.Path) -> None:
    _helper_global_config().parent.mkdir(parents=True, exist_ok=True)
    _helper_global_config().write_bytes(content)


def _helper_make_global_dir_unsearchable(root: pathlib.Path) -> None:
    _helper_write_global(b"core:\n  max_workers: 2\n", root)
    _helper_global_config().parent.chmod(0)


def _helper_make_project_symlink_loop(root: pathlib.Path) -> None:
    path = _helper_config(root)
    path.unlink()
    path.symlink_to(path.name)


def _helper_make_global_symlink_loop(root: pathlib.Path) -> None:
    _helper_write_global(b"core:\n  max_workers: 2\n", root)
    path = _helper_global_config()
    path.unlink()
    path.symlink_to(path.name)


def _helper_open_refusing_target(
    self: pathlib.Path,
    *args: object,
    original: Callable[..., object],
    target: pathlib.Path,
    err: OSError,
    **kwargs: object,
) -> object:
    if self == target:
        raise err
    return original(self, *args, **kwargs)


class _LookupErrorCase(NamedTuple):
    target_getter: Callable[[], pathlib.Path]
    errnum: int
    strerror: str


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
        _Refusal(_helper_make_project_dir_unsearchable, "Permission denied reading {file}", _WHOLE),
        marks=_NOT_ROOT,
        id="project-dir-unsearchable",
    ),
    pytest.param(
        _Refusal(
            _helper_make_global_dir_unsearchable,
            "Permission denied reading {global_file}",
            _WHOLE,
        ),
        marks=_NOT_ROOT,
        id="global-dir-unsearchable",
    ),
    pytest.param(
        _Refusal(_helper_make_project_symlink_loop, "Error reading {file}: ", _STARTS),
        id="project-symlink-loop",
    ),
    pytest.param(
        _Refusal(_helper_make_global_symlink_loop, "Error reading {global_file}: ", _STARTS),
        id="global-symlink-loop",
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
    project_parent = _helper_config(root).parent
    global_parent = _helper_global_config().parent
    global_parent.mkdir(parents=True, exist_ok=True)
    project_mode = stat.S_IMODE(project_parent.stat().st_mode)
    global_mode = stat.S_IMODE(global_parent.stat().st_mode)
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
            config_io.reload_config()

        assert re.fullmatch(re.escape(expected) + refusal.rest, str(refused.value), re.DOTALL), (
            f"the refusal read {refused.value}"
        )
        assert config_io.get_merged_config() is previous, "the merged config changed"
        assert state_dir.locate_state_dir(root) == root / "previous"
        assert state_dir.recorded_cache_roots() == kept_cache_roots
        assert _helper_state_dir_warnings(caplog) == []
    finally:
        project_parent.chmod(project_mode)
        global_parent.chmod(global_mode)
        state_dir.end_invocation(token)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _LookupErrorCase(config_io.get_local_config_path, errno.EIO, "Input/output error"),
            id="project-eio",
        ),
        pytest.param(
            _LookupErrorCase(config_io.get_local_config_path, errno.ESTALE, "Stale file handle"),
            id="project-estale",
        ),
        pytest.param(
            _LookupErrorCase(config_io.get_local_config_path, errno.EBADF, "Bad file descriptor"),
            id="project-ebadf",
        ),
        pytest.param(
            _LookupErrorCase(config_files.get_global_config_path, errno.EIO, "Input/output error"),
            id="global-eio",
        ),
        pytest.param(
            _LookupErrorCase(
                config_files.get_global_config_path, errno.ESTALE, "Stale file handle"
            ),
            id="global-estale",
        ),
        pytest.param(
            _LookupErrorCase(
                config_files.get_global_config_path, errno.EBADF, "Bad file descriptor"
            ),
            id="global-ebadf",
        ),
    ],
)
def test_reload_config_refuses_lookup_oserror(
    root: pathlib.Path,
    case: _LookupErrorCase,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed config open preserves the last good config and invocation records."""
    caplog.set_level(logging.WARNING, logger=state_dir.__name__)
    token = state_dir.begin_invocation(report=True)
    try:
        previous = config_io.get_merged_config()
        assert state_dir.locate_state_dir(root) == root / "previous"
        cache_roots = state_dir.recorded_cache_roots()
        assert cache_roots is not None, "the record keeps cache roots"
        cache_roots[root / "previous" / "cache"] = (root / "previous", True)
        kept_cache_roots = dict(cache_roots)
        target = case.target_getter()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(exist_ok=True)
        err = OSError(case.errnum, case.strerror)
        mocker.patch.object(
            pathlib.Path,
            "open",
            autospec=True,
            side_effect=functools.partial(
                _helper_open_refusing_target,
                original=pathlib.Path.open,
                target=target,
                err=err,
            ),
        )

        with pytest.raises(exceptions.ConfigError) as refused:
            config_io.reload_config()

        assert str(refused.value) == f"Error reading {target}: {err}"
        assert refused.value.__cause__ is err
        assert config_io.get_merged_config() is previous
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

        config_io.reload_config()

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

        config_io.reload_config()
        assert state_dir.locate_state_dir(root) == root / ".pivot"
        config_io.reload_config()
        assert state_dir.locate_state_dir(root) == root / ".pivot"

        assert _helper_state_dir_warnings(caplog) == [
            warning.format(root=root, file=_helper_config(root))
        ]
    finally:
        state_dir.end_invocation(token)


def _helper_read_then_prepare(
    load: Callable[[pathlib.Path], models.PivotConfig],
    prepare: Callable[[pathlib.Path], None],
    root: pathlib.Path,
) -> models.PivotConfig:
    """Read the merged candidate, then change its config before state-directory resolution."""
    merged = load(root)
    prepare(root)
    return merged


@pytest.mark.parametrize(
    ("prepare", "expected"),
    [
        pytest.param(
            functools.partial(_helper_write_project, b"\xff"),
            "{file} is not valid UTF-8",
            id="not-utf8",
        ),
        pytest.param(
            _helper_make_unreadable,
            "Permission denied reading {file}",
            marks=_NOT_ROOT,
            id="unreadable",
        ),
        pytest.param(
            _helper_make_project_dir_unsearchable,
            "Permission denied reading {file}",
            marks=_NOT_ROOT,
            id="dir-unsearchable",
        ),
    ],
)
def test_reload_config_keeps_the_last_state_dir_resolution(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    prepare: Callable[[pathlib.Path], None],
    expected: str,
) -> None:
    """The merged read of a good candidate succeeds, then the project file's state-directory
    read is refused. The refusal names the project file, and neither the merged config nor any
    resolution of the record changes."""
    parent = _helper_config(root).parent
    orig_mode = stat.S_IMODE(parent.stat().st_mode)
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
            functools.partial(_helper_read_then_prepare, config_io._load_merged_config, prepare),
        )
        _helper_config(root).write_text("core:\n  max_workers: 4\n  state_dir: other\n")

        with pytest.raises(exceptions.ConfigError) as refused:
            config_io.reload_config()

        assert str(refused.value) == expected.format(file=_helper_config(root))
        assert config_io.get_merged_config() is previous, "the merged config changed"
        assert state_dir.locate_state_dir(root) == root / "previous"
        assert state_dir.recorded_cache_roots() == kept_cache_roots
    finally:
        parent.chmod(orig_mode)
        state_dir.end_invocation(token)


def test_reload_config_success_invalidates_dependent_records(
    root: pathlib.Path,
) -> None:
    """The record holds another project's resolution, an empty value's fallback and a cache
    root. A refused candidate keeps all three; an accepted one forgets them, so later lookups
    read the files again."""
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
            config_io.reload_config()

        assert state_dir.locate_state_dir(root) == root / "previous"
        assert state_dir.locate_state_dir(other) == other / ".pivot"
        assert state_dir.recorded_cache_roots() == {other / "old-cache": (other / ".pivot", True)}

        _helper_config(root).write_text("core:\n  max_workers: 4\n  state_dir: accepted\n")
        config_io.reload_config()

        assert state_dir.locate_state_dir(root) == root / "accepted"
        assert state_dir.locate_state_dir(other) == other / "replaced"
        assert state_dir.recorded_cache_roots() == {}
    finally:
        state_dir.end_invocation(token)


def test_reload_config_outside_a_record_installs_a_good_config(root: pathlib.Path) -> None:
    """With no record, the merged config is the new one and every state-directory lookup reads
    the file again."""
    previous = config_io.get_merged_config()
    assert state_dir.recorded_cache_roots() is None, "a test runs outside any record"
    _helper_config(root).write_text("core:\n  max_workers: 4\n  state_dir: next\n")

    config_io.reload_config()

    assert config_io.get_merged_config() is not previous
    assert config_io.get_merged_config().core.max_workers == 4
    assert state_dir.locate_state_dir(root) == root / "next"
    _helper_config(root).write_text("core:\n  state_dir: latest\n")
    assert state_dir.locate_state_dir(root) == root / "latest"


def test_reload_config_outside_a_record_keeps_the_merged_config_on_a_refusal(
    root: pathlib.Path,
) -> None:
    """With no record, a refused candidate keeps the last good merged config, and a
    state-directory lookup reads the file again, so it refuses too."""
    previous = config_io.get_merged_config()
    assert state_dir.recorded_cache_roots() is None, "a test runs outside any record"
    _helper_config(root).write_text("core: [\n")

    with pytest.raises(exceptions.ConfigError):
        config_io.reload_config()

    assert config_io.get_merged_config() is previous, "the merged config changed"
    with pytest.raises(exceptions.ConfigError):
        state_dir.locate_state_dir(root)
    _helper_config(root).write_text("core:\n  state_dir: latest\n")
    assert state_dir.locate_state_dir(root) == root / "latest"


_CONFIG_READERS = [
    pytest.param(functools.partial(config_files.load_yaml, as_dict=True), id="load_yaml-dict"),
    pytest.param(functools.partial(config_files.load_yaml, as_dict=False), id="load_yaml-raw"),
    pytest.param(config_files.comment_lines, id="comment_lines"),
    pytest.param(
        functools.partial(config_files.read_config_file_value, key="core.max_workers"),
        id="read_config_file_value",
    ),
]


@pytest.mark.parametrize(
    "directory",
    [
        pytest.param(".", id="missing-file"),
        pytest.param("missing", id="missing-parent"),
    ],
)
def test_config_files_absent_returns_empty_defaults(tmp_path: pathlib.Path, directory: str) -> None:
    """An absent config file or parent keeps every reader's empty default."""
    path = tmp_path / directory / "config.yaml"

    assert config_files.load_yaml(path, as_dict=True) == {}
    assert config_files.load_yaml(path, as_dict=False) is None
    assert config_files.comment_lines(path) == ""
    assert config_files.read_config_file_value(path, "core.max_workers") == (False, None)


def test_config_files_parent_not_directory_returns_empty_defaults(tmp_path: pathlib.Path) -> None:
    """A config beneath a regular file keeps every reader's empty default."""
    parent = tmp_path / "not-a-directory"
    parent.write_text("not a directory")
    path = parent / "config.yaml"

    assert config_files.load_yaml(path, as_dict=True) == {}
    assert config_files.load_yaml(path, as_dict=False) is None
    assert config_files.comment_lines(path) == ""
    assert config_files.read_config_file_value(path, "core.max_workers") == (False, None)


@pytest.mark.parametrize("read", _CONFIG_READERS)
def test_config_files_symlink_loop_is_refused(
    tmp_path: pathlib.Path, read: Callable[[pathlib.Path], object]
) -> None:
    """A real self-referential config symlink is a refused read, never an absent file."""
    path = tmp_path / "config.yaml"
    path.symlink_to(path.name)

    with pytest.raises(exceptions.ConfigError) as refused:
        read(path)

    cause = refused.value.__cause__
    assert isinstance(cause, OSError)
    assert cause.errno == errno.ELOOP
    assert cause.filename == str(path)
    assert str(refused.value) == f"Error reading {path}: {cause}"


@pytest.mark.parametrize(
    "err",
    [
        pytest.param(
            FileNotFoundError(errno.ENOENT, "No such file or directory"), id="late-file-not-found"
        ),
        pytest.param(
            NotADirectoryError(errno.ENOTDIR, "Not a directory"), id="late-not-a-directory"
        ),
    ],
)
def test_opened_read_failure_is_not_absence(tmp_path: pathlib.Path, err: OSError) -> None:
    """An exception after a successful open is a read error, not absence or a second yield."""
    path = tmp_path / "config.yaml"
    content = "core:\n  max_workers: 2\n"
    path.write_text(content)

    with pytest.raises(exceptions.ConfigError) as refused, config_files._opened(path) as opened:
        assert opened is not None, "the existing config was reported absent"
        assert opened.read() == content
        raise err

    assert str(refused.value) == f"Error reading {path}: {err}"
    assert refused.value.__cause__ is err


@_NOT_ROOT
@pytest.mark.parametrize("read", _CONFIG_READERS)
def test_config_files_unsearchable_parent_raises_permission_error(
    tmp_path: pathlib.Path, read: Callable[[pathlib.Path], object]
) -> None:
    """An unsearchable parent is a refused config read, not an absent config."""
    parent = tmp_path / "config"
    parent.mkdir()
    path = parent / "config.yaml"
    path.write_text("core:\n  max_workers: 2\n")
    try:
        parent.chmod(0)

        with pytest.raises(exceptions.ConfigError) as refused:
            read(path)

        assert str(refused.value) == f"Permission denied reading {path}"
        assert refused.value.__cause__ is None
    finally:
        parent.chmod(0o755)


@pytest.mark.parametrize("read", _CONFIG_READERS)
@pytest.mark.parametrize(
    ("errnum", "strerror"),
    [
        pytest.param(errno.EIO, "Input/output error", id="eio"),
        pytest.param(errno.ESTALE, "Stale file handle", id="estale"),
        pytest.param(errno.EBADF, "Bad file descriptor", id="ebadf"),
    ],
)
def test_config_files_lookup_oserror_chains_config_error(
    tmp_path: pathlib.Path,
    read: Callable[[pathlib.Path], object],
    errnum: int,
    strerror: str,
    mocker: MockerFixture,
) -> None:
    """Every config reader chains filesystem open failures to its config error."""
    path = tmp_path / "config.yaml"
    path.write_text("core:\n  max_workers: 2\n")
    err = OSError(errnum, strerror)
    mocker.patch.object(
        pathlib.Path,
        "open",
        autospec=True,
        side_effect=functools.partial(
            _helper_open_refusing_target, original=pathlib.Path.open, target=path, err=err
        ),
    )

    with pytest.raises(exceptions.ConfigError) as refused:
        read(path)

    assert str(refused.value) == f"Error reading {path}: {err}"
    assert refused.value.__cause__ is err
