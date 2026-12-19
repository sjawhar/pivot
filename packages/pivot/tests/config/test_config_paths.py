import logging
import os
import pathlib
import pickle
import re

import pytest

from pivot import config, config_files, exceptions, project
from pivot import state_dir as state_dir_mod
from pivot.config import io as config_io
from pivot.exceptions import ConfigError


@pytest.fixture
def project_root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Set up a project root with .pivot directory."""
    pivot_dir = tmp_path / ".pivot"
    pivot_dir.mkdir()
    monkeypatch.setattr(project, "_project_root_cache", None)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _write_config(project_root: pathlib.Path, content: str) -> None:
    """Helper to write config file."""
    config_file = project_root / ".pivot" / "config.yaml"
    config_file.write_text(content)
    config_io.clear_config_cache()


def test_ensure_state_dir_does_not_create_a_project_marker(tmp_path: pathlib.Path) -> None:
    """A pipeline constructed outside a project must not turn its parent into a project."""
    result = state_dir_mod.ensure_state_dir(tmp_path)

    assert result == tmp_path / ".pivot"
    assert not result.exists()


# --- cache.dir tests ---


def test_cache_dir_from_config(project_root: pathlib.Path) -> None:
    """Config cache.dir is respected."""
    _write_config(project_root, "cache:\n  dir: custom-cache\n")

    result = config.get_cache_dir()
    assert result == project_root / "custom-cache"


def test_cache_dir_absolute_path(project_root: pathlib.Path) -> None:
    """Absolute paths in config are used as-is."""
    absolute_cache = project_root / "absolute-cache"
    _write_config(project_root, f"cache:\n  dir: {absolute_cache}\n")

    result = config.get_cache_dir()
    assert result == absolute_cache


def test_cache_dir_relative_path(project_root: pathlib.Path) -> None:
    """Relative paths resolved from project root."""
    _write_config(project_root, "cache:\n  dir: data/my-cache\n")

    result = config.get_cache_dir()
    assert result == project_root / "data" / "my-cache"


def test_cache_dir_default_when_no_config(project_root: pathlib.Path) -> None:
    """Default .pivot/cache is used when no config exists."""
    # No config file written

    result = config.get_cache_dir()
    assert result == project_root / ".pivot" / "cache"


def test_cache_dir_default_uses_the_configured_state_dir(project_root: pathlib.Path) -> None:
    """The implicit cache follows core.state_dir."""
    _write_config(project_root, "core:\n  state_dir: alternate-state\n")

    result = config.get_cache_dir()

    assert result == project_root / "alternate-state" / "cache"


# --- PIVOT_CACHE_DIR env var tests ---


def test_cache_dir_env_var_overrides_config(
    project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PIVOT_CACHE_DIR env var takes precedence over config file."""
    _write_config(project_root, "cache:\n  dir: config-cache\n")
    monkeypatch.setenv("PIVOT_CACHE_DIR", "env-cache")

    result = config.get_cache_dir()
    assert result == project_root / "env-cache"


def test_cache_dir_env_var_absolute_path(
    project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absolute path in PIVOT_CACHE_DIR is used as-is."""
    absolute_cache = project_root / "absolute-env-cache"
    monkeypatch.setenv("PIVOT_CACHE_DIR", str(absolute_cache))

    result = config.get_cache_dir()
    assert result == absolute_cache


def test_cache_dir_env_var_relative_path(
    project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative path in PIVOT_CACHE_DIR resolved against project root."""
    monkeypatch.setenv("PIVOT_CACHE_DIR", "data/env-cache")

    result = config.get_cache_dir()
    assert result == project_root / "data" / "env-cache"


def test_cache_dir_env_var_empty_uses_config(
    project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty PIVOT_CACHE_DIR treated as unset, falls back to config."""
    _write_config(project_root, "cache:\n  dir: config-cache\n")
    monkeypatch.setenv("PIVOT_CACHE_DIR", "")

    result = config.get_cache_dir()
    assert result == project_root / "config-cache"


def test_cache_dir_env_var_whitespace_only_uses_config(
    project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whitespace-only PIVOT_CACHE_DIR treated as unset, falls back to config."""
    _write_config(project_root, "cache:\n  dir: config-cache\n")
    monkeypatch.setenv("PIVOT_CACHE_DIR", "   ")

    result = config.get_cache_dir()
    assert result == project_root / "config-cache"


def test_cache_dir_env_var_without_config(
    project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PIVOT_CACHE_DIR works even when no config file exists."""
    monkeypatch.setenv("PIVOT_CACHE_DIR", "env-only-cache")

    result = config.get_cache_dir()
    assert result == project_root / "env-only-cache"


# --- core.state_dir tests ---


def test_state_dir_from_config(project_root: pathlib.Path) -> None:
    """Config core.state_dir is respected."""
    _write_config(project_root, "core:\n  state_dir: custom-state\n")

    result = config.get_state_dir()
    assert result == project_root / "custom-state"


def test_state_dir_absolute_path(project_root: pathlib.Path) -> None:
    """Absolute state_dir paths in config are used as-is."""
    absolute_state = project_root / "absolute-state"
    _write_config(project_root, f"core:\n  state_dir: {absolute_state}\n")

    result = config.get_state_dir()
    assert result == absolute_state


def test_state_dir_default_when_no_config(project_root: pathlib.Path) -> None:
    """Default .pivot is used when no config exists."""
    # No config file written

    result = config.get_state_dir()
    assert result == project_root / ".pivot"


def test_state_dir_for_reads_the_project_configuration(project_root: pathlib.Path) -> None:
    """The project resolver is the source of truth for state location."""
    _write_config(project_root, "core:\n  state_dir: custom-state\n")

    assert state_dir_mod.state_dir_for(project_root) == project_root / "custom-state"


def test_state_dir_lookup_outside_invocation_reads_changed_bytes_with_same_timestamp(
    project_root: pathlib.Path,
) -> None:
    """Outside a state-directory record every lookup reads the file again; neither its size
    nor its mtime is trusted."""
    config_file = project_root / ".pivot" / "config.yaml"
    config_file.write_text("core:\n  state_dir: alpha\n")
    stat = config_file.stat()
    assert state_dir_mod.state_dir_for(project_root) == project_root / "alpha"

    config_file.write_text("core:\n  state_dir: betaa\n")
    os.utime(config_file, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert config_file.stat().st_size == stat.st_size
    assert config_file.stat().st_mtime_ns == stat.st_mtime_ns
    assert state_dir_mod.state_dir_for(project_root) == project_root / "betaa"


def test_state_dir_lookup_outside_invocation_never_reuses_an_answer_from_other_bytes(
    project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A config rewritten while a lookup reads it decides that lookup only.

    The first lookup's parse sees the file rewritten (`betaa`), and the file then returns to
    its first bytes (`alpha`). Nothing outside a record remembers an answer, so the next lookup
    reads `alpha` again; an answer filed under the bytes read before the rewrite would be
    `betaa`.
    """
    config_file = project_root / ".pivot" / "config.yaml"
    first = "core:\n  state_dir: alpha\n"
    config_file.write_text(first)
    read = config_files.read_config_file_value
    rewrites = ["core:\n  state_dir: betaa\n"]

    def _read_while_the_file_is_rewritten(path: pathlib.Path, key: str) -> tuple[bool, object]:
        if not rewrites:
            return read(path, key)
        path.write_text(rewrites.pop())
        try:
            return read(path, key)
        finally:
            path.write_text(first)

    monkeypatch.setattr(config_files, "read_config_file_value", _read_while_the_file_is_rewritten)

    assert state_dir_mod.state_dir_for(project_root) == project_root / "betaa"
    assert config_file.read_text() == first
    assert state_dir_mod.state_dir_for(project_root) == project_root / "alpha"


@pytest.mark.parametrize(
    ("value", "error"),
    [("''", exceptions.EmptyStateDirError), ("5", ConfigError), ("[unclosed", ConfigError)],
    ids=["empty", "integer", "invalid-yaml"],
)
def test_a_record_keeps_an_unusable_value_and_reads_the_config_once(
    project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    error: type[ConfigError],
) -> None:
    """Inside one record a value that cannot be used is read once: every later lookup raises
    the same error again, and every fallback (`''` to `.pivot`) answers from the record."""
    (project_root / ".pivot" / "config.yaml").write_text(f"core:\n  state_dir: {value}\n")
    read = config_files.read_config_file_value
    reads = list[pathlib.Path]()

    def _counted(path: pathlib.Path, key: str) -> tuple[bool, object]:
        reads.append(path)
        return read(path, key)

    monkeypatch.setattr(config_files, "read_config_file_value", _counted)
    token = state_dir_mod.begin_invocation(report=False)
    try:
        messages = set[str]()
        for _ in range(3):
            with pytest.raises(ConfigError) as caught:
                state_dir_mod.state_dir_for(project_root)
            assert caught.type is error
            messages.add(str(caught.value))
        default = project_root / ".pivot"
        assert state_dir_mod.state_dir_or_default(project_root) == default
        if error is exceptions.EmptyStateDirError:
            assert state_dir_mod.locate_state_dir(project_root) == default
    finally:
        state_dir_mod.end_invocation(token)

    assert len(messages) == 1, messages
    assert reads == [project_root / ".pivot" / "config.yaml"]


def test_a_record_keeps_the_failure_it_decided_for_a_path_that_cannot_be_a_directory(
    project_root: pathlib.Path,
) -> None:
    """A record decides once, with the value, that a regular file where the state directory
    goes fails a command that needs the configured directory: it gets the path, before and
    after the file goes, and nothing creates it. Its stages' directory stays `.pivot`."""
    (project_root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: s1\n")
    (project_root / "s1").write_text("a regular file\n")
    default = project_root / ".pivot"
    token = state_dir_mod.begin_invocation(report=False)
    try:
        resolution = state_dir_mod.resolution_for(project_root)
        assert isinstance(resolution, exceptions.StateDirTargetError)
        assert not resolution.fallback
        assert state_dir_mod.state_dir_or_default(project_root) == default
        assert state_dir_mod.locate_state_dir(project_root) == project_root / "s1"
        (project_root / "s1").unlink()
        assert state_dir_mod.state_dir_or_default(project_root) == default
        assert state_dir_mod.locate_state_dir(project_root) == project_root / "s1"
        assert state_dir_mod.ensure_state_dir(project_root) == project_root / "s1"
        assert state_dir_mod.state_dir_for(project_root) == project_root / "s1"
    finally:
        state_dir_mod.end_invocation(token)

    assert not (project_root / "s1").exists()
    assert state_dir_mod.state_dir_or_default(project_root) == project_root / "s1"


@pytest.mark.parametrize("entries", [("state.lmdb", "locks"), ("state.lmdb",), ("locks",)])
def test_a_record_falls_back_only_where_052_ran(
    project_root: pathlib.Path, entries: tuple[str, ...]
) -> None:
    """A state directory without write permission falls back to `.pivot` for every reader only
    where Pivot 0.5.2 ran a command there: both the database and the lock directory it opens
    are present, so it had to create neither. Without one of them 0.5.2 failed on this path,
    and so does the command: it gets the path, and nothing creates it."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permission bits")
    (project_root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: s1\n")
    s1 = project_root / "s1"
    for entry in entries:
        (s1 / entry).mkdir(parents=True)
    s1.chmod(0o555)
    default = project_root / ".pivot"
    falls_back = set(entries) == {"state.lmdb", "locks"}
    expected = default if falls_back else s1
    token = state_dir_mod.begin_invocation(report=False)
    try:
        resolution = state_dir_mod.resolution_for(project_root)
        assert isinstance(resolution, exceptions.StateDirTargetError)
        assert resolution.fallback is falls_back
        # What the command writes goes to `.pivot` either way; only a command that needs the
        # configured directory sees the difference.
        assert state_dir_mod.state_dir_or_default(project_root) == default
        assert state_dir_mod.locate_state_dir(project_root) == expected
        assert state_dir_mod.ensure_state_dir(project_root) == expected
        s1.chmod(0o755)
        assert state_dir_mod.locate_state_dir(project_root) == expected
        assert state_dir_mod.state_dir_or_default(project_root) == default
    finally:
        s1.chmod(0o755)
        state_dir_mod.end_invocation(token)


@pytest.mark.parametrize("fallback", [False, True])
def test_a_kept_path_outcome_survives_pickling(fallback: bool) -> None:
    """A worker receives its Pivot process's outcome for an unusable path whole."""
    error = exceptions.StateDirTargetError("why", pathlib.Path("/project/s1"), fallback)
    copied = pickle.loads(pickle.dumps(error))

    assert (type(copied), str(copied), copied.path, copied.fallback) == (
        exceptions.StateDirTargetError,
        "why",
        pathlib.Path("/project/s1"),
        fallback,
    )


# --- Error handling tests ---


def test_invalid_yaml_raises_config_error(project_root: pathlib.Path) -> None:
    """Malformed YAML raises ConfigError."""
    _write_config(project_root, "cache:\n  dir: [invalid\n")  # Unclosed bracket

    with pytest.raises(ConfigError):
        config.get_cache_dir()


def test_invalid_type_raises_validation_error(project_root: pathlib.Path) -> None:
    """A value of the wrong type raises ConfigValidationError naming its key, the project file
    that sets it, the value and the type the config model expects."""
    _write_config(project_root, "cache:\n  dir:\n    - list\n    - not\n    - string\n")
    project_file = project_root / ".pivot" / "config.yaml"
    clause = (
        f"Invalid config cache.dir in {project_file}: ['list', 'not', 'string']; "
        + "expected Input should be a valid string"
    )

    with pytest.raises(exceptions.ConfigValidationError, match=f"^{re.escape(clause)}$"):
        config.get_cache_dir()


@pytest.mark.parametrize("cwd_is_project", [False, True])
def test_locate_cache_dir_uses_the_supplied_root_not_the_current_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, cwd_is_project: bool
) -> None:
    current = tmp_path / "current"
    current.mkdir()
    other = tmp_path / "other"
    (other / ".pivot").mkdir(parents=True)
    _write_config(other, "cache:\n  dir: other-cache\n")
    if cwd_is_project:
        (current / ".pivot").mkdir()
        _write_config(current, "cache:\n  dir: current-cache\n")
    monkeypatch.chdir(current)
    monkeypatch.setattr(project, "_project_root_cache", None)
    if cwd_is_project:
        assert config.locate_cache_dir() == current / "current-cache"

    assert config.locate_cache_dir(other) == other / "other-cache"

    if cwd_is_project:
        assert config.locate_cache_dir() == current / "current-cache"


def test_locate_cache_dir_resolves_an_environment_override_from_the_supplied_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    (root / ".pivot").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(project, "_project_root_cache", None)
    monkeypatch.setenv("PIVOT_CACHE_DIR", "relative-cache")

    assert config.locate_cache_dir(root) == root / "relative-cache"


def test_cache_stage_overlap_does_not_enumerate_cache_path_parents(
    project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(project_root, "cache:\n  dir: custom-cache\n")
    cache_path = project_root / "custom-cache"
    original = pathlib.Path.is_relative_to

    def reject_cache_parent_walk(current: pathlib.Path, other: pathlib.Path) -> bool:
        if current == cache_path or other == cache_path:
            raise AssertionError("cache/stage overlap allocated the cache path's ancestor Paths")
        return original(current, other)

    monkeypatch.setattr(pathlib.Path, "is_relative_to", reject_cache_parent_walk)

    assert config.locate_cache_dir() == cache_path


@pytest.mark.parametrize(
    ("cache_value", "fallback"),
    [
        ("state/stages", True),
        ("state/stages/inside", True),
        ("state", True),
        ("state/stages-copy", False),
        ("state-cache", False),
    ],
)
def test_cache_stage_overlap_preserves_component_boundaries(
    project_root: pathlib.Path, cache_value: str, fallback: bool
) -> None:
    _write_config(project_root, f"core:\n  state_dir: state\ncache:\n  dir: {cache_value}\n")

    actual = config.locate_cache_dir()

    expected = project_root / "state" / "cache" if fallback else project_root / cache_value
    assert actual == expected


def _helper_touch(path: pathlib.Path, seconds: int) -> None:
    """Give ``path`` the mtime ``seconds``, as an edit of it does."""
    os.utime(path, ns=(seconds * 1_000_000_000, seconds * 1_000_000_000))


def _helper_state_dir_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == "pivot.state_dir"]


def _helper_fall_back(project_root: pathlib.Path) -> None:
    """One command's record that reports: the state directory of a command 0.5.2 ran."""
    token = state_dir_mod.begin_invocation(report=True)
    try:
        assert state_dir_mod.state_dir_or_default(project_root) == project_root / ".pivot"
    finally:
        state_dir_mod.end_invocation(token)


def test_an_unusable_core_state_dir_is_named_once_until_its_config_changes(
    project_root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two commands of one process that fall back from a ``core.state_dir`` that cannot be used
    name it once while `.pivot/config.yaml` is unchanged on disk, and again once it changes."""
    config_path = project_root / ".pivot" / "config.yaml"
    _write_config(project_root, "core:\n  state_dir: ''\n")
    _helper_touch(config_path, 1)
    caplog.set_level(logging.WARNING, logger="pivot.state_dir")

    for _ in range(2):
        _helper_fall_back(project_root)
    once = _helper_state_dir_warnings(caplog)
    _helper_touch(config_path, 2)
    _helper_fall_back(project_root)

    assert len(once) == 1, once
    assert _helper_state_dir_warnings(caplog) == once * 2


def _helper_report_ignored_global(project_root: pathlib.Path) -> None:
    token = state_dir_mod.begin_invocation(report=True)
    try:
        state_dir_mod.warn_if_global_state_dir_ignored(project_root, shadowed=False)
    finally:
        state_dir_mod.end_invocation(token)


def test_an_ignored_global_core_state_dir_is_named_once_until_the_global_file_changes(
    project_root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two commands of one process name the global ``core.state_dir`` they ignore once while the
    global config file is unchanged on disk, and again once it changes."""
    global_path = config_files.get_global_config_path()
    global_path.parent.mkdir(parents=True)
    global_path.write_text("core:\n  state_dir: elsewhere\n")
    _helper_touch(global_path, 1)
    caplog.set_level(logging.WARNING, logger="pivot.state_dir")

    for _ in range(2):
        _helper_report_ignored_global(project_root)
    once = _helper_state_dir_warnings(caplog)
    _helper_touch(global_path, 2)
    _helper_report_ignored_global(project_root)

    assert len(once) == 1, once
    assert str(global_path) in once[0]
    assert _helper_state_dir_warnings(caplog) == once * 2


def test_an_ignored_global_core_state_dir_put_back_after_a_clean_read_is_named_again(
    project_root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A command that finds no ``core.state_dir`` in the global config file shows the warning
    given before gone, so the value put back, at the file's old modification time (a copy that
    keeps its times), is named again."""
    global_path = config_files.get_global_config_path()
    global_path.parent.mkdir(parents=True)
    caplog.set_level(logging.WARNING, logger="pivot.state_dir")

    for text in (
        ("core:\n  state_dir: elsewhere\n",) * 2
        + ("cache:\n  dir: c\n",)
        + ("core:\n  state_dir: elsewhere\n",)
    ):
        global_path.write_text(text)
        _helper_touch(global_path, 1)
        _helper_report_ignored_global(project_root)

    warnings = _helper_state_dir_warnings(caplog)
    assert len(warnings) == 2, warnings
    assert len(set(warnings)) == 1, warnings


def _helper_load_as_a_library(project_root: pathlib.Path) -> None:
    """One library entry point's record, reporting the state directory a load decided."""
    with state_dir_mod.entry_invocation():
        resolution = state_dir_mod.resolution_for(project_root)
        assert isinstance(resolution, exceptions.StateDirTargetError)
        state_dir_mod.report_unusable_path_to_library(project_root, resolution)


def test_a_path_that_cannot_be_the_state_directory_is_named_to_a_library_once_until_it_changes(
    project_root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two pipeline loads of one library caller name a ``core.state_dir`` path that cannot be a
    directory once while that path is unchanged on disk, and again once it changes, though
    `.pivot/config.yaml` does not."""
    _write_config(project_root, "core:\n  state_dir: s1\n")
    target = project_root / "s1"
    target.write_text("a regular file\n")
    _helper_touch(target, 1)
    caplog.set_level(logging.WARNING, logger="pivot.state_dir")

    for _ in range(2):
        _helper_load_as_a_library(project_root)
    once = _helper_state_dir_warnings(caplog)
    _helper_touch(target, 2)
    _helper_load_as_a_library(project_root)

    assert len(once) == 1, once
    assert _helper_state_dir_warnings(caplog) == once * 2


def _helper_state_dir(project_root: pathlib.Path) -> pathlib.Path:
    """One command's record that reports: the state directory of a command 0.5.2 ran."""
    token = state_dir_mod.begin_invocation(report=True)
    try:
        return state_dir_mod.state_dir_or_default(project_root)
    finally:
        state_dir_mod.end_invocation(token)


def test_a_fallback_from_a_path_that_cannot_be_the_state_directory_is_named_until_it_changes(
    project_root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Commands that fall back from a ``core.state_dir`` path that cannot be a directory name it
    once while that path is unchanged on disk, and again once it changes, though
    `.pivot/config.yaml` does not."""
    _write_config(project_root, "core:\n  state_dir: s1\n")
    target = project_root / "s1"
    target.write_text("a regular file\n")
    _helper_touch(target, 1)
    caplog.set_level(logging.WARNING, logger="pivot.state_dir")

    dirs = [_helper_state_dir(project_root) for _ in range(2)]
    once = _helper_state_dir_warnings(caplog)
    _helper_touch(target, 2)
    dirs.append(_helper_state_dir(project_root))

    assert dirs == [project_root / ".pivot"] * 3
    assert len(once) == 1, once
    assert str(target) in once[0]
    assert _helper_state_dir_warnings(caplog) == once * 2


def test_a_state_directory_path_put_right_and_broken_again_is_named_again(
    project_root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A command that finds the ``core.state_dir`` path usable shows its problem gone: when a
    later command finds it broken again, in the very state named before, it names it again."""
    _write_config(project_root, "core:\n  state_dir: s1\n")
    target = project_root / "s1"
    target.write_text("a regular file\n")
    _helper_touch(target, 1)
    caplog.set_level(logging.WARNING, logger="pivot.state_dir")

    dirs = [_helper_state_dir(project_root)]
    once = _helper_state_dir_warnings(caplog)
    target.unlink()
    target.mkdir()
    dirs.append(_helper_state_dir(project_root))
    target.rmdir()
    target.write_text("a regular file\n")
    _helper_touch(target, 1)
    dirs.append(_helper_state_dir(project_root))

    assert dirs == [project_root / ".pivot", target, project_root / ".pivot"]
    assert len(once) == 1, once
    assert _helper_state_dir_warnings(caplog) == once * 2
