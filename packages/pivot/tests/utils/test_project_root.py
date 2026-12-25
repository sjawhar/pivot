import contextlib
import os
import sys
import threading
import types
import typing
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from pivot import exceptions, project

type _Trace = Callable[[types.FrameType, str, object], _Trace | None]


def _helper_counted_lookups(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The working directory of each walk up for a project (`find_project_root`) from now on."""
    counted = list[str]()
    real = project.find_project_root

    def counting() -> Path:
        counted.append(os.getcwd())
        return real()

    monkeypatch.setattr(project, "find_project_root", counting)
    return counted


# --- Tests for find_project_root() ---


@pytest.mark.parametrize(
    ("directories", "work_dir", "expected_root_subpath", "expect_error"),
    [
        pytest.param([".pivot"], ".", "", False, id="pivot_at_root"),
        pytest.param([".pivot", "src/nested"], "src/nested", "", False, id="pivot_from_subdir"),
        pytest.param(
            [".pivot", "src/very/deeply/nested/dir"],
            "src/very/deeply/nested/dir",
            "",
            False,
            id="pivot_from_deeply_nested_subdir",
        ),
        pytest.param([".pivot", "child/.pivot"], "child", "", False, id="topmost_over_nearest"),
        pytest.param(
            [".pivot", "mid/.pivot", "mid/deep/.pivot"],
            "mid/deep",
            "",
            False,
            id="topmost_over_nearest_and_mid",
        ),
        pytest.param(
            ["outer/.pivot", "outer/inner/.pivot"],
            "outer/inner",
            "outer",
            False,
            id="nested_pivot_returns_outer",
        ),
        pytest.param([".git"], ".", "", True, id="git_only_raises"),
        pytest.param(["no_markers"], "no_markers", "", True, id="no_markers_raises"),
    ],
)
def test_find_project_root(
    tmp_path: Path,
    directories: list[str],
    work_dir: str,
    expected_root_subpath: str,
    expect_error: bool,
) -> None:
    """Should find project root by walking up to top-most .pivot directory."""
    for directory in directories:
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)

    with contextlib.chdir(tmp_path / work_dir):
        if expect_error:
            with pytest.raises(exceptions.ProjectNotInitializedError):
                project.find_project_root()
        else:
            root = project.find_project_root()
            expected = tmp_path if not expected_root_subpath else tmp_path / expected_root_subpath
            assert root == expected, f"Expected {expected}, got {root}"


def test_find_project_root_ignores_pivot_file(tmp_path: Path) -> None:
    """Should ignore .pivot that is a file, not a directory."""
    (tmp_path / ".pivot").write_text("not a directory")
    subdir = tmp_path / "project"
    subdir.mkdir()
    (subdir / ".pivot").mkdir()

    with contextlib.chdir(subdir):
        root = project.find_project_root()
        assert root == subdir, "Should use .pivot directory, not file"


def test_find_project_root_follows_pivot_symlink(tmp_path: Path) -> None:
    """Should recognize .pivot even when it's a symlink to a directory."""
    real_pivot = tmp_path / ".real_pivot"
    real_pivot.mkdir()
    pivot_symlink = tmp_path / ".pivot"
    pivot_symlink.symlink_to(real_pivot)

    # Verify precondition: symlink exists and points to directory
    assert pivot_symlink.is_symlink(), "Test setup: .pivot should be a symlink"
    assert pivot_symlink.is_dir(), "Test setup: .pivot symlink should point to directory"

    with contextlib.chdir(tmp_path):
        root = project.find_project_root()
        assert root == tmp_path


def test_find_project_root_ignores_broken_symlink(tmp_path: Path) -> None:
    """Should ignore .pivot that is a broken/dangling symlink."""
    # Create broken symlink at root
    broken_symlink = tmp_path / ".pivot"
    broken_symlink.symlink_to(tmp_path / "nonexistent_target")

    # Verify precondition: symlink is broken
    assert broken_symlink.is_symlink(), "Test setup: .pivot should be a symlink"
    assert not broken_symlink.is_dir(), "Test setup: broken symlink should not be a directory"

    # Create valid .pivot in subdirectory
    subdir = tmp_path / "project"
    subdir.mkdir()
    (subdir / ".pivot").mkdir()

    with contextlib.chdir(subdir):
        root = project.find_project_root()
        assert root == subdir, "Should use valid .pivot directory, not broken symlink"


def test_find_project_root_raises_for_only_broken_symlink(tmp_path: Path) -> None:
    """Should raise error when only .pivot is a broken symlink."""
    broken_symlink = tmp_path / ".pivot"
    broken_symlink.symlink_to(tmp_path / "nonexistent_target")

    with contextlib.chdir(tmp_path), pytest.raises(exceptions.ProjectNotInitializedError):
        project.find_project_root()


def test_find_project_root_at_filesystem_root(tmp_path: Path) -> None:
    """Should raise error when no .pivot exists in directory hierarchy."""
    # Create a directory without .pivot anywhere above it
    # tmp_path itself won't have .pivot, and we don't create one
    no_pivot_dir = tmp_path / "no_pivot_here"
    no_pivot_dir.mkdir()

    with contextlib.chdir(no_pivot_dir):
        with pytest.raises(exceptions.ProjectNotInitializedError) as exc_info:
            project.find_project_root()

        # Verify error message is helpful
        assert "No .pivot directory found" in str(exc_info.value)
        assert "pivot init" in str(exc_info.value)


def test_find_project_root_error_message_includes_cwd(tmp_path: Path) -> None:
    """Error message should include the current directory for context."""
    no_pivot_dir = tmp_path / "my_project"
    no_pivot_dir.mkdir()

    with contextlib.chdir(no_pivot_dir):
        with pytest.raises(exceptions.ProjectNotInitializedError) as exc_info:
            project.find_project_root()

        # Error should mention the directory searched from
        assert str(no_pivot_dir) in str(exc_info.value)


# --- Tests for get_project_root() caching ---


def test_get_project_root_caches_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Should cache result after first call."""
    (tmp_path / ".pivot").mkdir()

    with contextlib.chdir(tmp_path):
        project.forget_root()

        root1 = project.get_project_root()
        assert root1 == tmp_path

        root2 = project.get_project_root()
        assert root2 == tmp_path
        assert root2 is root1, "Should return same cached object"


def test_get_project_root_respects_cached_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Should return cached value even if cwd changes."""
    (tmp_path / ".pivot").mkdir()

    subdir = tmp_path / "subdir"
    subdir.mkdir()

    with contextlib.chdir(tmp_path):
        project.forget_root()
        root1 = project.get_project_root()

    with contextlib.chdir(subdir):
        root2 = project.get_project_root()
        assert root2 == tmp_path, "Should return cached root, not re-search"
        assert root2 is root1


def test_no_project_is_kept_for_the_working_directory_it_was_looked_for_from_until_forget_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no `.pivot` above the working directory, `project_root_if_any` walks up once from it:
    again from another working directory, and again from that one after `forget_root()`."""
    first, second = tmp_path.resolve() / "first", tmp_path.resolve() / "second"
    first.mkdir()
    second.mkdir()
    assert not any((parent / ".pivot").exists() for parent in tmp_path.resolve().parents)
    looked = _helper_counted_lookups(monkeypatch)

    monkeypatch.chdir(first)
    project.forget_root()
    found = [project.project_root_if_any(), project.project_root_if_any()]
    monkeypatch.chdir(second)
    found.append(project.project_root_if_any())
    project.forget_root()
    found.append(project.project_root_if_any())

    assert found == [None] * 4
    assert looked == [str(first), str(second), str(second)]


@contextlib.contextmanager
def _helper_setting(root: Path) -> Iterator[None]:
    """`project.set_root(root)`, as the block a second thread enters (`_SecondThread`)."""
    project.set_root(root)
    yield


@contextlib.contextmanager
def _helper_forgetting(_root: Path) -> Iterator[None]:
    """`project.forget_root()`, as the block a second thread enters (`_SecondThread`)."""
    project.forget_root()
    yield


@typing.final
class _SecondThread:
    """A second thread inside the block `store(root)` from `start` until `leave`, with
    `project._root_lock` replaced by a lock that reports a thread finding it held: `start`
    returns once that thread is inside the block or waits for a lookup to release the lock."""

    def __init__(
        self,
        store: Callable[[Path], contextlib.AbstractContextManager[None]],
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._store = store
        self._root = root
        self._lock = threading.Lock()
        self._settled = threading.Event()
        self._inside = threading.Event()
        self._leave = threading.Event()
        self._thread = threading.Thread(target=self._storing)
        monkeypatch.setattr(project, "_root_lock", self)

    def __enter__(self) -> None:
        if not self._lock.acquire(blocking=False):
            self._settled.set()
            self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self._lock.release()

    def _storing(self) -> None:
        with self._store(self._root):
            self._inside.set()
            self._settled.set()
            self._leave.wait(timeout=60)

    def start(self) -> None:
        self._thread.start()
        self._settled.wait(timeout=60)

    def inside(self) -> bool:
        """Whether the second thread is inside its block."""
        return self._inside.wait(timeout=60)

    def leave(self) -> None:
        self._leave.set()
        if self._thread.is_alive():
            self._thread.join(timeout=60)


def _helper_paused_once(
    call: Callable[[], Path | None],
    code: types.CodeType,
    variable: str | None,
    pause: Callable[[], None],
) -> list[Path | None]:
    """What `call()` gives on a new thread (nothing where it raises), which runs `pause()` once:
    as it enters a frame of `code` where `variable` is None, else at the first line traced in such
    a frame with `variable` bound."""
    given = list[Path | None]()
    paused = list[bool]()

    def local_trace(frame: types.FrameType, event: str, arg: object) -> _Trace | None:
        if not paused and event == "line" and variable in frame.f_locals:
            paused.append(True)
            pause()
        return local_trace

    def global_trace(frame: types.FrameType, event: str, arg: object) -> _Trace | None:
        if frame.f_code is not code:
            return None
        if variable is not None:
            return local_trace
        if not paused:
            paused.append(True)
            pause()
        return None

    def calling() -> None:
        previous = sys.gettrace()
        sys.settrace(global_trace)
        try:
            given.append(call())
        finally:
            sys.settrace(previous)

    thread = threading.Thread(target=calling)
    thread.start()
    thread.join(timeout=60)
    return given


@pytest.mark.parametrize(
    ("with_project", "paused_in", "variable", "store", "found_name", "held_name"),
    [
        pytest.param(
            False,
            project.find_project_root,
            None,
            project.bound_root,
            None,
            "stored",
            id="no-project-walking-up-bound",
        ),
        pytest.param(
            True,
            project.find_project_root,
            None,
            project.bound_root,
            "stored",
            "stored",
            id="a-project-walking-up-bound",
        ),
        pytest.param(
            False,
            project._keep_root,
            "current",
            project.bound_root,
            None,
            "stored",
            id="no-project-keeping-bound",
        ),
        pytest.param(
            True,
            project._keep_root,
            "current",
            project.bound_root,
            "work",
            "stored",
            id="a-project-keeping-bound",
        ),
        pytest.param(
            True,
            project._keep_root,
            "current",
            _helper_setting,
            "work",
            "stored",
            id="a-project-keeping-set",
        ),
        pytest.param(
            True,
            project._keep_root,
            "current",
            _helper_forgetting,
            "work",
            "elsewhere",
            id="a-project-keeping-forgotten",
        ),
    ],
)
def test_a_store_of_the_root_a_second_thread_makes_during_a_lookup_is_not_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_project: bool,
    paused_in: types.FunctionType,
    variable: str | None,
    store: Callable[[Path], contextlib.AbstractContextManager[None]],
    found_name: str | None,
    held_name: str,
) -> None:
    """A second thread stores the root (binds `stored`, sets it, or forgets the root) while a
    lookup on another thread is paused: as it walks up from the working directory, to no project
    (`project_root_if_any`) or to one (`get_project_root`), or once it has read the root before
    keeping what it found. The lookup gives the stored root where it read the root after the
    store, else what it found, the store waiting for it to keep that. Then, from another working
    directory `elsewhere` that holds a project, the root is the stored one, or `elsewhere` after a
    forget."""
    work = tmp_path.resolve() / "work"
    (work / ".pivot" if with_project else work).mkdir(parents=True)
    for name in ("stored", "elsewhere"):
        (tmp_path.resolve() / name / ".pivot").mkdir(parents=True)
    assert not any((parent / ".pivot").exists() for parent in work.parents)
    monkeypatch.chdir(work)
    project.forget_root()
    lookup = project.get_project_root if with_project else project.project_root_if_any
    second = _SecondThread(store, tmp_path.resolve() / "stored", monkeypatch)
    try:
        found = _helper_paused_once(lookup, paused_in.__code__, variable, second.start)
        assert second.inside()
        monkeypatch.chdir(tmp_path / "elsewhere")
        held = project.project_root_if_any()
    finally:
        second.leave()

    expected = None if found_name is None else tmp_path.resolve() / found_name
    assert [found, held] == [[expected], tmp_path.resolve() / held_name]


# --- Tests for resolve_path() ---


@pytest.mark.parametrize(
    ("input_path", "expected_relative"),
    [
        pytest.param("data/input.csv", "data/input.csv", id="relative"),
        pytest.param("data/../models/model.pkl", "models/model.pkl", id="parent_ref"),
        pytest.param("data//input.csv", "data/input.csv", id="redundant_slashes"),
        pytest.param("", ".", id="empty"),
        pytest.param(".", ".", id="dot"),
    ],
)
def test_resolve_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, input_path: str, expected_relative: str
) -> None:
    """Should resolve paths relative to project root, not cwd."""
    (tmp_path / ".pivot").mkdir()

    # Work from subdirectory to prove resolution is from project root
    subdir = tmp_path / "src" / "pivot"
    subdir.mkdir(parents=True)

    with contextlib.chdir(subdir):
        project.forget_root()

        resolved = project.resolve_path(input_path)
        expected = (tmp_path / expected_relative).resolve()
        assert resolved == expected


def test_resolve_absolute_path_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Should return absolute paths unchanged (already absolute)."""
    (tmp_path / ".pivot").mkdir()

    with contextlib.chdir(tmp_path):
        project.forget_root()

        absolute_path = "/tmp/output.csv"
        resolved = project.resolve_path(absolute_path)
        assert resolved == Path(absolute_path).resolve()


# --- Tests for normalize_path() ---


def test_normalize_path_preserves_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Should preserve symlinks in path (not resolve to real path)."""
    (tmp_path / ".pivot").mkdir()

    # Create real directory and symlink to it
    real_dir = tmp_path / "real_data"
    real_dir.mkdir()
    symlink_dir = tmp_path / "data"
    symlink_dir.symlink_to(real_dir)

    # Create file inside the real directory
    data_file = real_dir / "input.csv"
    data_file.write_text("test")

    with contextlib.chdir(tmp_path):
        project.forget_root()

        # normalize_path should preserve the symlink
        normalized = project.normalize_path("data/input.csv")
        assert normalized == tmp_path / "data" / "input.csv", "Should preserve symlink in path"

        # resolve_path should follow the symlink
        resolved = project.resolve_path("data/input.csv")
        assert resolved == tmp_path / "real_data" / "input.csv", (
            "resolve_path should follow symlink"
        )


def test_normalize_path_allows_outside_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Should allow paths outside project root (caller validates if needed)."""
    (tmp_path / ".pivot").mkdir()

    # Create symlink pointing outside project
    outside_dir = tmp_path.parent / "outside_project"
    outside_dir.mkdir(exist_ok=True)
    symlink = tmp_path / "link_to_outside"
    symlink.symlink_to(outside_dir)

    with contextlib.chdir(tmp_path):
        project.forget_root()

        # Should not raise - returns normalized path preserving symlink
        normalized = project.normalize_path("link_to_outside/file.csv")
        assert normalized == tmp_path / "link_to_outside" / "file.csv"


def test_normalize_path_handles_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Should handle absolute paths correctly."""
    (tmp_path / ".pivot").mkdir()

    # Create symlink with absolute path
    real_dir = tmp_path / "real_data"
    real_dir.mkdir()
    symlink_dir = tmp_path / "data"
    symlink_dir.symlink_to(real_dir)

    with contextlib.chdir(tmp_path):
        project.forget_root()

        # Absolute path with symlink should be preserved
        abs_path = str(tmp_path / "data" / "file.csv")
        normalized = project.normalize_path(abs_path)
        assert normalized == tmp_path / "data" / "file.csv"


def test_normalize_path_from_subdirectory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Should resolve paths relative to project root, not cwd."""
    (tmp_path / ".pivot").mkdir()

    # Create symlink at project root
    real_dir = tmp_path / "real_data"
    real_dir.mkdir()
    symlink_dir = tmp_path / "data"
    symlink_dir.symlink_to(real_dir)

    # Work from subdirectory
    subdir = tmp_path / "src"
    subdir.mkdir()

    with contextlib.chdir(subdir):
        project.forget_root()

        # Should resolve from project root (tmp_path), preserving symlink
        normalized = project.normalize_path("data/file.csv")
        assert normalized == tmp_path / "data" / "file.csv"


# --- Tests for contains_symlink_in_path() ---


def test_contains_symlink_detects_symlinked_directory(tmp_path: Path) -> None:
    """Should detect when path goes through symlinked directory."""
    # Create real directory and symlink to it
    real_dir = tmp_path / "real_data"
    real_dir.mkdir()
    symlink_dir = tmp_path / "data"
    symlink_dir.symlink_to(real_dir)

    # Check file inside symlinked directory
    file_path = symlink_dir / "file.csv"
    assert project.contains_symlink_in_path(file_path, tmp_path), (
        "Should detect symlinked directory"
    )


def test_contains_symlink_no_symlinks(tmp_path: Path) -> None:
    """Should return False when path contains no symlinks."""
    # Regular directory path
    regular_dir = tmp_path / "data"
    regular_dir.mkdir()
    file_path = regular_dir / "file.csv"

    assert not project.contains_symlink_in_path(file_path, tmp_path), (
        "Should return False for regular paths"
    )


def test_contains_symlink_nested_symlinks(tmp_path: Path) -> None:
    """Should detect symlinks in nested paths."""
    # Create nested structure with symlink in middle
    real_dir = tmp_path / "real_data"
    real_dir.mkdir()
    symlink_dir = tmp_path / "data"
    symlink_dir.symlink_to(real_dir)

    # Create subdirectory inside symlinked dir
    subdir = real_dir / "subdir"
    subdir.mkdir()

    # Check file in nested structure
    file_path = symlink_dir / "subdir" / "file.csv"
    assert project.contains_symlink_in_path(file_path, tmp_path), (
        "Should detect symlink in nested path"
    )


def test_contains_symlink_symlinked_file(tmp_path: Path) -> None:
    """Should detect when the file itself is a symlink."""
    # Create regular directory
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Create real file and symlink to it
    real_file = tmp_path / "real_file.csv"
    real_file.write_text("test")
    symlink_file = data_dir / "file.csv"
    symlink_file.symlink_to(real_file)

    assert project.contains_symlink_in_path(symlink_file, tmp_path), "Should detect symlinked file"


def test_contains_symlink_stops_at_base(tmp_path: Path) -> None:
    """Should stop checking at base directory, not check base itself."""
    # Create symlink as base
    real_dir = tmp_path / "real_base"
    real_dir.mkdir()
    symlink_base = tmp_path / "base"
    symlink_base.symlink_to(real_dir)

    # Create file inside real directory
    file_path = real_dir / "file.csv"

    # Should not check the base itself
    assert not project.contains_symlink_in_path(file_path, symlink_base), (
        "Should not check base directory for symlinks"
    )


# --- Tests for resolve_path_for_comparison() ---


def test_resolve_path_for_comparison_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Should resolve existing file normally."""
    (tmp_path / ".pivot").mkdir()
    test_file = tmp_path / "data.csv"
    test_file.write_text("test")

    with contextlib.chdir(tmp_path):
        project.forget_root()
        result = project.resolve_path_for_comparison("data.csv", "dependency")
        assert result == test_file.resolve()


def test_resolve_path_for_comparison_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Should resolve missing files without raising (Path.resolve() doesn't raise)."""
    (tmp_path / ".pivot").mkdir()

    with contextlib.chdir(tmp_path):
        project.forget_root()
        # Missing file - still resolves (Path.resolve() doesn't raise for missing files)
        result = project.resolve_path_for_comparison("missing.csv", "dependency")
        # Returns resolved path even though file doesn't exist
        assert result == tmp_path / "missing.csv"
