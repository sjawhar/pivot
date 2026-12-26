"""The scope the installed-distribution reads depend on beside the files: the worker path and
pivot's directories (`installed_distributions.Scope`). The scope kept for `sys.path`
(`installed_distributions.sys_path_scope`) is kept for one copy of it and the two functions it was
worked out with, until `reset`, and a relative entry of the worker path is joined to the working
directory. Every test lays out its distributions by hand and starts no process."""

import functools
import pathlib
import sys
from collections.abc import Callable, Collection, Iterable, Sequence

import pytest
from tests import dist_reads

from pivot import fingerprint, installed_distributions


def test_a_relative_worker_path_entry_follows_the_working_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative entry of the worker path names a directory under the working directory, as a
    new worker inherits it, so the same path in another working directory holds other installs:
    `alpha`, keyed from the directory whose `site-packages` holds it, gives no key from one whose
    `site-packages` holds only `beta`."""
    dist_reads.project_at(tmp_path, monkeypatch)
    first, second = tmp_path / "first", tmp_path / "second"
    for directory, name in ((first, "alpha"), (second, "beta")):
        (directory / "site-packages").mkdir(parents=True)
        dist_reads.local(directory / "site-packages", name)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"alpha": dist_reads.module(first / "site-packages" / "alpha.py")},
        ["site-packages"],
        (),
        foresee=None,
    )

    monkeypatch.chdir(first)
    from_first = keys()
    monkeypatch.chdir(second)
    from_second = keys()

    assert [from_first, from_second] == [
        installed_distributions.DistributionKeys(
            {"dist:alpha": dist_reads.key({"alpha.py": b"VALUE = 1\n"})}, []
        ),
        installed_distributions.DistributionKeys({}, []),
    ]


def test_a_change_of_sys_path_while_the_worker_scope_is_worked_out_keeps_the_scope_of_its_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sys.path` gains an entry while the worker's scope is worked out from it (another thread's
    import puts a directory on it, here while pivot's directories are read): the scope is that of
    the copy of `sys.path` it was worked out from, kept for that copy alone, so the next ask, with
    `sys.path` unchanged since, gives the scope that holds the entry."""
    first, added = str(tmp_path / "first"), str(tmp_path / "added")
    monkeypatch.setattr(sys, "path", [first])
    installed_distributions.reset()
    real = fingerprint._pivot_dir_names

    def adding() -> list[str]:
        if added not in sys.path:
            sys.path.append(added)
        return real()

    monkeypatch.setattr(fingerprint, "_pivot_dir_names", adding)
    during = fingerprint._library_scope()
    after = fingerprint._library_scope()

    assert [during.path, after.path] == [(first,), (first, added)]


def test_reset_forgets_the_worker_scope_kept_for_sys_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker scope kept for `sys.path` (`installed_distributions.sys_path_scope`) keeps
    pivot's directories as they were when it was worked out, since only a test changes them,
    until `installed_distributions.reset` forgets it: the next ask takes them again."""
    added = tmp_path / "pivot"
    monkeypatch.setattr(sys, "path", [str(tmp_path / "first")])
    installed_distributions.reset()
    first = fingerprint._library_scope()
    monkeypatch.setattr(
        fingerprint, "_PIVOT_PACKAGE_DIRS", (*fingerprint._PIVOT_PACKAGE_DIRS, added)
    )
    kept = fingerprint._library_scope()
    installed_distributions.reset()
    again = fingerprint._library_scope()

    assert [str(added) in scope.pivot_dirs for scope in (first, kept, again)] == [
        False,
        False,
        True,
    ]


def _helper_worker_path(entries: Iterable[object]) -> list[str]:
    """A worker path: the entries of `sys.path` that are text."""
    return [entry for entry in entries if isinstance(entry, str)]


def _helper_worker_path_and_root(entries: Iterable[object]) -> list[str]:
    """`_helper_worker_path`, then `/`."""
    return [*_helper_worker_path(entries), "/"]


def _helper_no_pivot_dirs() -> tuple[str, ...]:
    return ()


def _helper_root_as_pivot_dir() -> tuple[str, ...]:
    return ("/",)


@pytest.mark.parametrize(
    ("worker_path", "pivot_dirs", "expected_path", "expected_dirs"),
    [
        pytest.param(
            _helper_worker_path_and_root,
            _helper_no_pivot_dirs,
            ("/",),
            frozenset[str](),
            id="another-worker-path",
        ),
        pytest.param(
            _helper_worker_path,
            _helper_root_as_pivot_dir,
            (),
            frozenset({"/"}),
            id="other-pivot-dirs",
        ),
    ],
)
def test_the_worker_scope_kept_for_sys_path_is_kept_for_the_functions_it_was_worked_out_with(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_path: Callable[[Iterable[object]], Sequence[str]],
    pivot_dirs: Callable[[], Collection[str]],
    expected_path: tuple[str, ...],
    expected_dirs: frozenset[str],
) -> None:
    """The worker scope kept for `sys.path` (`installed_distributions.sys_path_scope`) is kept for
    the worker-path and pivot's-directories functions it was worked out with: with `sys.path`
    unchanged, another of either gives the scope that one works out."""
    entry = str(tmp_path / "entry")
    monkeypatch.setattr(sys, "path", [entry])
    installed_distributions.reset()
    first = installed_distributions.sys_path_scope(_helper_worker_path, _helper_no_pivot_dirs)
    second = installed_distributions.sys_path_scope(worker_path, pivot_dirs)

    assert [first, second] == [
        installed_distributions.Scope((entry,), frozenset()),
        installed_distributions.Scope((entry, *expected_path), expected_dirs),
    ]


def test_a_file_is_judged_again_after_each_change_of_sys_path_in_place(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`site-packages/flitlib.py`, outside the root, links to a checkout's file, with an editable
    install's RECORD that lists it (flit's `install --symlink`): library code on a worker path
    without that `site-packages`, user code on one with it. `sys.path`, the same list throughout,
    gains that entry and loses it again in place; each change gives the other answer."""
    dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "outside" / "site-packages"
    metadata = dist_reads.local(site, "flitlib")
    (metadata / "direct_url.json").write_bytes(dist_reads.EDITABLE_URL)
    checkout = tmp_path / "checkout" / "flitlib.py"
    checkout.parent.mkdir()
    (site / "flitlib.py").rename(checkout)
    (site / "flitlib.py").symlink_to(checkout)
    file = str(site / "flitlib.py")
    path = [str(tmp_path / "other")]
    monkeypatch.setattr(sys, "path", path)

    found = [fingerprint.is_library_file(file)]
    path.append(str(site))
    found.append(fingerprint.is_library_file(file))
    path.remove(str(site))
    found.append(fingerprint.is_library_file(file))

    assert found == [True, False, True]
