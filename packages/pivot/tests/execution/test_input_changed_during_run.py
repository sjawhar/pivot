"""An input that changes while the stage that reads it runs: nobody can tell which bytes the stage
read, so its result is never taken for the one of the recorded inputs.

Each stage here makes the change itself, as another process would at that moment, so no test
depends on timing.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING

import pytest

from pivot.executor import worker
from pivot.storage import input_looks
from tests import helpers

if TYPE_CHECKING:
    import multiprocessing as mp
    from collections.abc import Generator

    from pivot.types import OutputMessage

_PIVOT = pathlib.Path(sys.executable).parent / "pivot"

# ``change`` is what another process does to the input while ``copy`` runs. ``made`` is an output of
# another stage, by default a hard link to its object in the cache.
_PIPELINE = """\
import os
import pathlib
import shutil
import tempfile
import time

from pivot import Pipeline, stage


def change(words, made, many):
{change}


@stage
def make(seed: str) -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp()) / "made"
    out.write_text("made")
    return out


@stage
def copy(words: pathlib.Path, made: pathlib.Path, many: pathlib.Path) -> str:
    if os.path.exists("change"):
        change(words, made, many)
    texts = [words, made, *sorted(p for p in many.iterdir() if p.suffix == ".txt")]
    text = " ".join(path.read_text() for path in texts)
    if os.path.exists("change"):
        set_back(words, made, many)
    return text


def set_back(words, made, many):
{set_back}


with Pipeline("p") as pipeline:
    copy(
        pipeline.input("words.txt", t=pathlib.Path),
        make(pipeline.input("seed.txt")),
        pipeline.input("many", t=pathlib.Path),
    )
"""


def _helper_project(root: pathlib.Path, change: str, set_back: str) -> pathlib.Path:
    raw = root / "data" / "raw"
    (raw / "many").mkdir(parents=True)
    for name in ("words.txt", "seed.txt", "many/a.txt"):
        (raw / name).write_text("old")
    (root / ".pivotignore").write_text("*.tmp\n")
    (root / "pipeline.py").write_text(
        _PIPELINE.format(change=_helper_body(change), set_back=_helper_body(set_back))
    )
    subprocess.run(["git", "init", "-q", root], check=True)
    _ = _helper_pivot(root, "init")
    return root


def _helper_body(lines: str) -> str:
    return "\n".join(f"    {line}" for line in lines.split("; "))


def _helper_run(root: pathlib.Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_PIVOT, *args],
        cwd=root,
        env=os.environ | {"COLUMNS": "1000"},
        capture_output=True,
        text=True,
        timeout=300,
    )


def _helper_pivot(root: pathlib.Path, *args: str) -> str:
    done = _helper_run(root, *args)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout + done.stderr


def _helper_repro(root: pathlib.Path) -> tuple[str, str]:
    """The status and the reason of ``copy`` in one ``pivot repro --json``."""
    for line in _helper_pivot(root, "repro", "--json").splitlines():
        if line.startswith("{") and '"p/copy"' in line:
            event = json.loads(line)
            if event.get("stage") == "p/copy" and "status" in event:
                return event["status"], event.get("reason", "")
    raise AssertionError("pivot said nothing of p/copy")


def _helper_edit_code(root: pathlib.Path) -> None:
    pipeline = root / "pipeline.py"
    pipeline.write_text(pipeline.read_text().replace('" ".join', '"+".join'))


def _helper_copied(root: pathlib.Path) -> str:
    return (root / "data" / "p" / "copy.txt").read_text()


_KEEP_TIMES = (
    "before = words.stat(); words.write_text('new'); "
    + "os.utime(words, ns=(before.st_atime_ns, before.st_mtime_ns))"
)


@pytest.mark.parametrize(
    ("change", "set_back", "named", "read"),
    [
        ("words.write_text('new')", "words.write_text('old')", "words.txt", "new made old"),
        (_KEEP_TIMES, _KEEP_TIMES.replace("new", "old"), "words.txt", "new made old"),
        (
            "words.rename('aside'); words.write_text('new')",
            "os.replace('aside', words)",
            "words.txt",
            "new made old",
        ),
        (
            "made.rename('aside'); made.write_text('new')",
            "os.replace('aside', made)",
            "data/p/make.dat",
            "old new old",
        ),
        (
            "(many / 'a.txt').write_text('new')",
            "(many / 'a.txt').write_text('old')",
            "data/raw/many/a.txt",
            "old made new",
        ),
        (
            # The pause is longer than any tick of the clock that stamps files
            "(many / 'note.tmp').write_text('ignored'); time.sleep(0.05); "
            + "many.rename('aside'); shutil.copytree('aside', many); "
            + "(many / 'a.txt').write_text('new')",
            "shutil.rmtree(many); os.rename('aside', many)",
            "data/raw/many",
            "old made new",
        ),
    ],
    ids=["written", "times-kept", "replaced", "linked-output", "member", "directory-replaced"],
)
def test_a_result_is_not_kept_where_an_input_changed_during_the_run_and_is_back(
    tmp_path: pathlib.Path, change: str, set_back: str, named: str, read: str
) -> None:
    """The old bytes are back before the stage ends, so no later look at the inputs can tell."""
    root = _helper_project(tmp_path, change, set_back)
    (root / "change").touch()

    said = _helper_pivot(root, "repro")

    assert _helper_copied(root) == read, "the stage read the other bytes"
    assert "Stage 'p/copy' may have read other bytes than pivot recorded: " in said, said
    assert f"{named} changed while it ran" in said, said
    (root / "change").unlink()
    status, reason = _helper_repro(root)
    assert status == "ran"
    assert reason.startswith("An input changed while the previous run read it: "), reason
    assert _helper_copied(root) == "old made old"
    assert _helper_repro(root)[0] == "cached"


def test_a_result_is_not_kept_where_an_input_that_is_a_link_named_another_file_for_a_while(
    tmp_path: pathlib.Path,
) -> None:
    root = _helper_project(
        tmp_path,
        "words.rename('aside'); pathlib.Path('other').write_text('new'); "
        + "words.symlink_to(os.path.abspath('other'))",
        "os.replace('aside', words)",
    )
    words = root / "data" / "raw" / "words.txt"
    words.rename(root / "target")
    words.symlink_to(root / "target")
    (root / "change").touch()

    said = _helper_pivot(root, "repro")

    assert _helper_copied(root) == "new made old", "the stage read the other file"
    assert "words.txt changed while it ran" in said, said
    (root / "change").unlink()
    assert _helper_repro(root)[0] == "ran"
    assert _helper_copied(root) == "old made old"


@pytest.mark.parametrize(
    ("change", "set_back", "read", "later"),
    [
        ("words.write_text('new')", "pass", "new made old", False),
        ("words.write_text('new')", "pass", "new made old", True),
        ("words.write_text('new')", "words.unlink()", "new made old", False),
        ("(many / 'b.txt').write_text('new')", "pass", "old made old new", False),
    ],
    ids=["written", "written-and-one-run-later", "removed", "entry-added"],
)
def test_a_result_is_not_kept_where_an_input_is_set_back_after_the_run(
    tmp_path: pathlib.Path, change: str, set_back: str, read: str, later: bool
) -> None:
    """One run later the result would come from the run cache."""
    root = _helper_project(tmp_path, change, set_back)
    raw = root / "data" / "raw"
    (root / "change").touch()
    _ = _helper_pivot(root, "repro")
    assert _helper_copied(root) == read
    (root / "change").unlink()
    if later:
        assert _helper_repro(root)[0] == "ran"
        assert _helper_copied(root) == read
    (raw / "words.txt").write_text("old")
    (raw / "many" / "b.txt").unlink(missing_ok=True)

    _ = _helper_pivot(root, "repro")

    assert _helper_copied(root) == "old made old"


def test_a_linked_input_with_other_bytes_is_named_also_where_only_its_links_seem_to_have_changed(
    tmp_path: pathlib.Path,
) -> None:
    root = _helper_project(
        tmp_path,
        "os.link(made, 'another'); before = made.stat(); os.chmod(made, 0o644); "
        + "made.write_text('MADE'); os.chmod(made, before.st_mode); "
        + "os.utime(made, ns=(before.st_atime_ns, before.st_mtime_ns))",
        "pass",
    )
    (root / "change").touch()

    said = _helper_pivot(root, "repro")

    assert _helper_copied(root) == "old MADE old"
    assert "data/p/make.dat changed while it ran" in said, said


@pytest.mark.parametrize(
    ("change", "set_back"),
    [
        ("pass", "pass"),
        ("(many / 'note.tmp').write_text('ignored')", "pass"),
        ("(many / 'note.tmp').write_text('ignored')", "(many / 'note.tmp').unlink()"),
        ("os.link(made, 'another')", "pass"),
        ("words.read_text(); os.utime(words.parent)", "pass"),
    ],
    ids=["nothing", "ignored-file", "ignored-file-gone", "linked", "beside"],
)
def test_a_result_is_kept_where_no_input_changed_during_the_run(
    tmp_path: pathlib.Path, change: str, set_back: str
) -> None:
    """Every checkout of a shared cache that links an object moves its change time."""
    root = _helper_project(tmp_path, change, set_back)
    (root / "change").touch()

    said = _helper_pivot(root, "repro")

    assert (root / "data" / "p" / "make.dat").stat().st_nlink > 1, "the input is a hard link"
    assert "may have read other bytes" not in said, said
    assert _helper_repro(root)[0] == "cached"


def test_an_output_made_again_with_the_same_bytes_keeps_its_link(tmp_path: pathlib.Path) -> None:
    """Else each stage that reads the same file of the cache by another name then is marked."""
    root = _helper_project(tmp_path, "pass", "pass")
    made = root / "data" / "p" / "make.dat"
    _ = _helper_pivot(root, "repro")
    before = made.stat()
    assert before.st_nlink > 1, "it is a hard link"

    _ = _helper_pivot(root, "repro", "--force")

    now = made.stat()
    assert (now.st_ino, now.st_ctime_ns) == (before.st_ino, before.st_ctime_ns)
    assert _helper_repro(root)[0] == "cached"


@pytest.mark.parametrize("mode", ["copy", "symlink"])
def test_an_output_made_again_is_linked_as_the_configuration_says(
    tmp_path: pathlib.Path, mode: str
) -> None:
    """Also where it is a hard link with the same bytes, from before the configuration changed."""
    root = _helper_project(tmp_path, "pass", "pass")
    made = root / "data" / "p" / "make.dat"
    _ = _helper_pivot(root, "repro")
    assert made.stat().st_nlink > 1, "it is a hard link"
    _ = _helper_pivot(root, "config", "set", "cache.checkout_mode", mode)

    _ = _helper_pivot(root, "repro", "--force")

    assert made.is_symlink() == (mode == "symlink")
    assert made.is_symlink() or (made.stat().st_nlink == 1 and os.access(made, os.W_OK))


def test_an_output_of_a_run_that_commits_nothing_can_be_edited(tmp_path: pathlib.Path) -> None:
    """``pivot commit`` records what it then is. An edit of the link would be one of the cache."""
    root = _helper_project(tmp_path, "pass", "pass")
    made = root / "data" / "p" / "make.dat"
    _ = _helper_pivot(root, "repro")
    assert made.stat().st_nlink > 1, "it is a hard link"

    _ = _helper_pivot(root, "repro", "--force", "--no-commit")

    assert made.stat().st_nlink == 1
    assert os.access(made, os.W_OK)


def test_a_directory_of_a_run_that_commits_nothing_can_be_edited(tmp_path: pathlib.Path) -> None:
    root, _ = _helper_directory(tmp_path)

    _ = _helper_pivot(root, "repro", "--force", "--no-commit")

    made = root / "data" / "p" / "make.dat"
    assert _helper_looks(made) == {}
    assert all(os.access(one, os.W_OK) for one in made.rglob("*"))


@pytest.fixture
def other_device(tmp_path: pathlib.Path) -> Generator[pathlib.Path]:
    shm = pathlib.Path("/dev/shm")
    if not os.access(shm, os.W_OK) or shm.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip("no writable directory on another device than the project's")
    made = pathlib.Path(tempfile.mkdtemp(dir=shm))
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


def test_an_output_made_again_is_no_link_into_a_cache_of_before(
    tmp_path: pathlib.Path, other_device: pathlib.Path
) -> None:
    """A commit takes what it cannot link from the cache of now for the copy that it would make."""
    root = _helper_project(tmp_path, "pass", "pass")
    made = root / "data" / "p" / "make.dat"
    _ = _helper_pivot(root, "config", "set", "cache.checkout_mode", "hardlink,copy")
    _ = _helper_pivot(root, "repro")
    assert made.stat().st_nlink > 1, "it is a hard link"
    _ = _helper_pivot(root, "config", "set", "cache.dir", str(other_device))

    _ = _helper_pivot(root, "repro", "--force")

    assert made.read_bytes() == b"made"
    assert made.stat().st_nlink == 1


_A_DIRECTORY = """
import pathlib
import tempfile

from pivot import Pipeline, stage


@stage
def make(words: str) -> pathlib.Path:
    made = pathlib.Path(tempfile.mkdtemp()) / "made"
    (made / "deep").mkdir(parents=True)
    (made / "one.txt").write_text("one")
    (made / "deep/two.txt").write_text("two")
    (made / "deep/empty").mkdir()
    return made


with Pipeline("p") as pipeline:
    make(pipeline.input("words.txt"))
"""


def _helper_directory(root: pathlib.Path) -> tuple[pathlib.Path, dict[str, tuple[int, int]]]:
    """A directory output whose files are hard links, and how each of them looks."""
    root = _helper_project(root, "pass", "pass")
    (root / "pipeline.py").write_text(_A_DIRECTORY)
    _ = _helper_pivot(root, "repro")
    looks = _helper_looks(root / "data/p/make.dat")
    assert {*looks} == {"one.txt", "deep/two.txt"}
    return root, looks


def _helper_looks(made: pathlib.Path) -> dict[str, tuple[int, int]]:
    files = {str(one.relative_to(made)): one.stat() for one in made.rglob("*") if one.is_file()}
    return {name: (now.st_ino, now.st_ctime_ns) for name, now in files.items() if now.st_nlink > 1}


def test_a_directory_made_again_with_the_same_bytes_keeps_its_links(tmp_path: pathlib.Path) -> None:
    root, before = _helper_directory(tmp_path)

    _ = _helper_pivot(root, "repro", "--force")

    assert _helper_looks(root / "data/p/make.dat") == before


@pytest.mark.parametrize(
    ("edit", "name", "now"),
    [
        ("(made / 'one.txt').write_text('two')", "one.txt", "two"),
        ("(made / 'one.txt').chmod(0o755)", "one.txt", "one, executable"),
        ("(made / 'deep/empty').rmdir()", "deep/empty", "nothing"),
        ("(made / 'deep/more.txt').write_text('more')", "deep/more.txt", "more"),
        (
            "(made / 'deep/two.txt').unlink(); (made / 'deep/two.txt').mkdir()",
            "deep/two.txt",
            "dir",
        ),
    ],
    ids=["other-bytes", "executable", "one-less", "one-more", "a-directory-for-a-file"],
)
def test_a_directory_that_is_another_one_is_replaced(
    tmp_path: pathlib.Path, edit: str, name: str, now: str
) -> None:
    root, _ = _helper_directory(tmp_path)
    (root / "pipeline.py").write_text(
        _A_DIRECTORY.replace("    return made\n", f"    {edit}\n    return made\n")
    )

    _ = _helper_pivot(root, "repro")

    place = root / "data/p/make.dat" / name
    if place.is_file():
        found = place.read_text() + (", executable" if os.access(place, os.X_OK) else "")
    else:
        found = "dir" if place.is_dir() else "nothing"
    assert found == now


@pytest.mark.parametrize("content", [b"MADE", b"made"], ids=["other-bytes", "not-of-the-cache"])
def test_an_output_that_is_no_link_into_the_cache_is_replaced(
    tmp_path: pathlib.Path, content: bytes
) -> None:
    root = _helper_project(tmp_path, "pass", "pass")
    made, other = root / "data" / "p" / "make.dat", root / "other"
    _ = _helper_pivot(root, "repro")
    in_cache = made.stat().st_ino
    other.write_bytes(content)
    other.chmod(0o444)
    made.unlink()
    os.link(other, made)

    _ = _helper_pivot(root, "repro", "--force")

    assert made.read_bytes() == b"made"
    assert made.stat().st_ino == in_cache


def test_a_stage_that_writes_its_own_input_runs_every_time_and_says_why(
    tmp_path: pathlib.Path,
) -> None:
    """The same bytes each time, but nobody can tell its write from another process's."""
    root = _helper_project(tmp_path, "words.write_text(words.read_text())", "pass")
    (root / "change").touch()

    for _ in range(2):
        said = _helper_pivot(root, "repro")

        assert "data/raw/words.txt changed while it ran" in said, said
        assert "If this comes at every run, the stage or a program it starts writes there" in said


@pytest.mark.parametrize(
    ("no_commit", "code_edit"),
    [(False, False), (True, False), (True, True)],
    ids=["run", "no-commit-run", "no-commit-run-and-a-code-edit"],
)
def test_commit_keeps_the_mark_of_an_input_that_changed_during_the_run(
    tmp_path: pathlib.Path, no_commit: bool, code_edit: bool
) -> None:
    """The commit after a ``--no-commit`` run records that run, with the code it ran."""
    root = _helper_project(tmp_path, "words.write_text('new')", "words.write_text('old')")
    (root / "change").touch()
    _ = _helper_pivot(root, "repro", *(["--no-commit"] if no_commit else []))
    (root / "change").unlink()
    if code_edit:
        _helper_edit_code(root)

    _ = _helper_pivot(root, "commit", "p/copy")

    status, reason = _helper_repro(root)
    assert status == "ran"
    assert reason.startswith("An input changed while the previous run read it: "), reason
    assert _helper_copied(root) == ("old+made+old" if code_edit else "old made old")


def test_commit_after_a_code_edit_refuses_where_an_input_changed_during_the_run(
    tmp_path: pathlib.Path,
) -> None:
    """Its outputs hold bytes that no input holds now, and the mark is of the old code."""
    root = _helper_project(tmp_path, "words.write_text('new')", "words.write_text('old')")
    (root / "change").touch()
    _ = _helper_pivot(root, "repro")
    (root / "change").unlink()
    _helper_edit_code(root)

    done = _helper_run(root, "commit", "p/copy")

    said = done.stdout + done.stderr
    assert done.returncode != 0, said
    assert "An input changed while the previous run read it: data/raw/words.txt" in said, said
    assert _helper_repro(root)[0] == "ran"
    assert _helper_copied(root) == "old+made+old"


def test_the_stage_starts_once_a_change_would_move_the_time_of_each_input(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "raw.txt").write_text("old")
    order = list[str]()

    def _waits(looks: input_looks.InputLooks) -> None:
        assert not looks.changed().paths
        order.append("waited")

    def _runs(data: str) -> str:
        order.append("ran")
        return data

    monkeypatch.setattr(input_looks.InputLooks, "outlast_changes", _waits)
    info = helpers.worker_stage_info(_runs, tmp_path, worker_env)

    result = worker.execute_stage(helpers.WORKER_STAGE, info, worker_env, output_queue)

    assert result["status"] == "ran", result
    assert order == ["waited", "ran"]
