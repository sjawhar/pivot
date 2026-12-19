from __future__ import annotations

import json
import os
import stat
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from pivot.storage import removal
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

# A stage that fails leaves the others to be decided: under fail-fast the run may stop before it
# reaches them, while every prediction decides them
_KEEP_GOING = ("--keep-going",)

_HEADER = """\
import pathlib
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


"""

_TREE = "Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]"
_PLOT = "Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]"
_TEXT_TREE = "Annotated[dict[str, str], directory]"

# demo/p/cut mapped over plan's files: demo/p/cut@x writes data/demo/p/cut@x.yaml
_CUT_MAPPED = (
    _HEADER
    + "@stage\n"
    + "def cut(entry: dict[str, int]) -> dict[str, int]:\n"
    + '    return {"cut": entry["value"] * 2}\n\n\n'
    + 'with Pipeline("demo/p") as pipeline:\n'
    + '    cut(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n'
)

# demo/p/cut registered again under the same name with no ``pipeline.map``, writing a plot
_CUT_PLAIN = (
    "@stage\n"
    + f"def cut(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"cut": len(entries)}\n\n\n'
)

# demo/p writes the directory data/demo/p, holding f.csv; demo/d reads it
_CUT_P_D = (
    _HEADER
    + _CUT_PLAIN
    + "@stage\n"
    + f"def p(entries: dict[str, int]) -> {_TREE}:\n"
    + '    return {"f.csv": {"value": entries["x"]}}\n\n\n'
    + "@stage\n"
    + "def d(files: dict[str, dict[str, int]]) -> dict[str, int]:\n"
    + '    return {"files": len(files)}\n\n\n'
    + 'with Pipeline("demo/p") as inner:\n'
    + '    cut(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + 'with Pipeline("demo") as pipeline:\n'
    + '    d(p(pipeline.input("plan.yaml", t=dict[str, int])))\n\n'
    + "pipeline.include(inner)\n"
)

# demo/d reads the directory data/demo/p by path, which no stage writes
_CUT_READ = (
    _HEADER
    + _CUT_PLAIN
    + "@stage\n"
    + "def d(seen: pathlib.Path) -> dict[str, int]:\n"
    + '    return {"seen": int(seen.exists())}\n\n\n'
    + 'with Pipeline("demo/p") as inner:\n'
    + '    cut(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + 'with Pipeline("demo") as pipeline:\n'
    + '    d(pipeline.input("p", path="data/demo/p", t=pathlib.Path))\n\n'
    + "pipeline.include(inner)\n"
)

_S = (
    "@stage\n"
    + "def s(entries: dict[str, int]) -> dict[str, int]:\n"
    + '    return {"s": len(entries)}\n\n\n'
)
_S_PIPELINE = (
    'with Pipeline("demo") as pipeline:\n'
    + '    s(pipeline.input("plan.yaml", t=dict[str, int]))\n\n'
    + "pipeline.include(inner)\n"
)

# A valid ``.pvt`` naming meta.txt, beside it
_META_PVT = "path: meta.txt\nhash: 0123456789abcdef\nsize: 2\n"

# demo/n/sub mapped over plan's files: demo/n/sub@x writes the directory data/demo/n/sub@x,
# holding meta.txt and its own member meta.txt.pvt; demo/s writes data/demo/s.yaml
_SUB_PVT_MAPPED = (
    _HEADER
    + "@stage\n"
    + f"def sub(entry: dict[str, int]) -> {_TEXT_TREE}:\n"
    + '    return {"meta.txt": "m\\n", "meta.txt.pvt": '
    + json.dumps(_META_PVT)
    + "}\n\n\n"
    + _S
    + 'with Pipeline("demo/n") as inner:\n'
    + '    sub(inner.map(plan(inner.input("plan.yaml", t=dict[str, int]))))\n\n'
    + _S_PIPELINE
)

# demo/n/sub registered again under the same name with no ``pipeline.map``, writing a plot
_SUB_PVT_PLAIN = (
    _HEADER
    + "@stage\n"
    + f"def sub(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"sub": len(entries)}\n\n\n'
    + _S
    + 'with Pipeline("demo/n") as inner:\n'
    + '    sub(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + _S_PIPELINE
)

# p/t mapped over p/plan, writing a directory holding own.yaml
_T = (
    "@stage\n"
    + f"def t(entry: dict[str, int]) -> {_TREE}:\n"
    + '    return {"own.yaml": entry}\n\n\n'
)
_T_OUTER = (
    'with Pipeline("p") as pipeline:\n'
    + '    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))\n'
    + "    t(pipeline.map(planned))\n"
)
_T_ALONE = _HEADER + _T + _T_OUTER
# A pipeline named p/t@k maps u over its own plan, so u@j writes data/p/t@k/u@j, inside the
# output of p/t@k, holding meta.pvt
_T_NESTED = (
    _HEADER
    + _T
    + "@stage\n"
    + f"def u(entry: dict[str, int]) -> {_TREE}:\n"
    + '    return {"meta.pvt": entry}\n\n\n'
    + 'with Pipeline("p/t@k") as inner:\n'
    + '    u(inner.map(plan(inner.input("inner.yaml", t=dict[str, int]))))\n\n'
    + _T_OUTER
    + "\npipeline.include(inner)\n"
)
# p/t@k/u no longer mapped (a plot), and p/look, mapped over p/plan, reads p/t@k's own.yaml
_T_LOOKS = (
    _HEADER
    + _T
    + "@stage\n"
    + f"def u(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"u": len(entries)}\n\n\n'
    + "@stage\n"
    + "def look(entry: dict[str, int], seen: pathlib.Path) -> dict[str, int]:\n"
    + '    return {"value": entry["value"], "seen": int(seen.exists())}\n\n\n'
    + 'with Pipeline("p/t@k") as inner:\n'
    + '    u(inner.input("inner.yaml", t=dict[str, int]))\n\n'
    + _T_OUTER
    + "    look(\n"
    + "        pipeline.map(planned),\n"
    + '        pipeline.input("gone", path="data/p/t@k/own.yaml", t=pathlib.Path),\n'
    + "    )\n"
    + "\npipeline.include(inner)\n"
)

# q/T mapped over plan's files: q/T@x writes the directory data/q/T@x, holding own.txt
_Q_MAPPED = (
    _HEADER
    + "@stage\n"
    + f"def T(entry: dict[str, int]) -> {_TEXT_TREE}:\n"
    + '    return {"own.txt": "own\\n"}\n\n\n'
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n'
)
# q/T no longer mapped (a plot); stage f of a pipeline named q/T@x writes data/q/T@x/f/a.txt
# and b.txt, inside the output of q/T@x
_Q_NESTED = (
    _HEADER
    + "class Pair(TypedDict):\n"
    + "    a: str\n"
    + "    b: str\n\n\n"
    + "@stage\n"
    + f"def T(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + "@stage\n"
    + "def f(entries: dict[str, int]) -> Pair:\n"
    + '    return {"a": "a\\n", "b": "b\\n"}\n\n\n'
    + 'with Pipeline("q/T@x") as inner:\n'
    + '    f(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n\n'
    + "pipeline.include(inner)\n"
)

# The surfaces of ``agreement._prediction`` that give each stage the words of its decision
_WORDED = {"api", "status", "status_explain", "rpc", "dry_run", "leave_out"}


def _plan(root: pathlib.Path, entries: dict[str, int], name: str = "plan.yaml") -> None:
    raw = root / "data" / "raw" / name
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(yaml.safe_dump(entries))


def _project(tmp_path: pathlib.Path, first: str, entries: dict[str, int]) -> pathlib.Path:
    """A project whose plan holds ``entries``, ``first`` run whole."""
    root, _ = helpers.git_project(tmp_path)
    _plan(root, entries)
    (root / "pipeline.py").write_text(first)
    agreement._seed(root)
    return root


def _placed(directory: pathlib.Path, make: Callable[[], object]) -> None:
    """Run ``make``, which adds an entry in ``directory``, with the owner write bit of
    ``directory`` set for it; then give ``directory`` its mode back."""
    mode = stat.S_IMODE(os.stat(directory).st_mode)
    directory.chmod(mode | stat.S_IWUSR)
    try:
        make()
    finally:
        directory.chmod(mode)


def _agreed(root: pathlib.Path) -> tuple[agreement._Predicted, agreement._Ran]:
    """Every surface's prediction of `pivot repro --keep-going`, then that run: each surface
    names each stage's outcome, run key and stages waited on as the run does."""
    predicted = agreement._prediction(root, extra=_KEEP_GOING)
    ran = agreement._run(root, extra=_KEEP_GOING)
    agreement.assert_agree(predicted, ran)
    assert isinstance(predicted, agreement._Predicted)
    assert isinstance(ran, agreement._Ran)
    return predicted, ran


def _completed(ran: agreement._Ran, stage: str) -> dict[str, Any]:
    (event,) = [
        event
        for event in ran.events
        if event["type"] == "stage_complete" and event["stage"] == stage
    ]
    return event


def _assert_worded_as_the_run(
    predicted: agreement._Predicted, ran: agreement._Ran, stage: str
) -> dict[str, Any]:
    """Each surface that words its decisions gives ``stage`` the reason the run's
    `stage_complete` event gives it: the error its restore meets, or the restore that passes.
    The run's event."""
    event = _completed(ran, stage)
    words = {surface: rows[stage]["reason"] for surface, rows in predicted.rows.items()}
    (decided,) = [row for row in predicted.api_rows if row["stage"] == stage]
    words["api"] = decided["reason"]
    assert set(words) == _WORDED, sorted(words)
    assert words == dict.fromkeys(_WORDED, event["reason"]), (words, event)
    return event


def _removed(ran: agreement._Ran) -> list[str]:
    """Each instance the run removed: at its start, and at an expansion."""
    return sorted(
        name
        for event in ran.events
        if event["type"] in ("instances_removed", "stages_expanded")
        for name in (event["removed"] if "removed" in event else list[str]())
    )


def _foreseen_removals(predicted: agreement._Predicted) -> dict[str, list[str]]:
    """The instances the dry run says the run removes (`would_remove`), and those `pivot
    status` reports orphaned."""
    document = json.loads(predicted.commands["dry_run"].stdout)
    status = json.loads(predicted.commands["status"].stdout)
    return {
        "dry_run": sorted(document["would_remove"] if "would_remove" in document else {}),
        "status": sorted(row["name"] for row in status["stages"] if row["status"] == "orphaned"),
    }


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_a_directory_output_holding_an_unreadable_file_the_start_removes_is_skip(
    tmp_path: pathlib.Path,
) -> None:
    """demo/p/cut was mapped over key x, so demo/p/cut@x's lock records data/demo/p/cut@x.yaml;
    demo/p/cut is now plain. Stage demo/p writes the directory data/demo/p, which its lock
    records holding f.csv alone, and stage demo/d reads it. data/demo/p holds f.csv and
    cut@x.yaml again, at mode 0000. The run's start removes demo/p/cut@x, so demo/p and demo/d
    skip: every prediction hashes data/demo/p leaving cut@x.yaml out unread, with the run's
    outcome, run key and stages waited on."""
    root = _project(tmp_path, _CUT_MAPPED, {"x": 1})
    out = root / "data" / "demo" / "p"
    held = out / "cut@x.yaml"
    body = held.read_bytes()
    (root / "pipeline.py").write_text(_CUT_P_D)
    agreement._seed(root, "demo/d")
    _placed(out, lambda: held.write_bytes(body))
    held.chmod(0)

    _, ran = _agreed(root)

    assert (ran["demo/p"].outcome, ran["demo/d"].outcome) == ("skip", "skip")
    assert "demo/p/cut@x" in _removed(ran)
    assert sorted(os.listdir(out)) == ["f.csv"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_a_directory_dependency_holding_an_unreadable_file_the_start_removes_is_skip(
    tmp_path: pathlib.Path,
) -> None:
    """demo/d reads data/demo/p by path, no stage's output, and its lock records it holding
    f.csv alone. data/demo/p holds f.csv and, at mode 0000, cut@x.yaml, which the lock of
    demo/p/cut@x, an instance of demo/p/cut from when it was mapped, records. The run's start
    removes demo/p/cut@x, so demo/d skips: every prediction hashes the dependency leaving
    cut@x.yaml out unread, with the run's outcome, run key and stages waited on."""
    root = _project(tmp_path, _CUT_MAPPED, {"x": 1})
    out = root / "data" / "demo" / "p"
    held = out / "cut@x.yaml"
    body = held.read_bytes()
    held.unlink()
    removal.clear_path(out / "plan")
    (out / "f.csv").write_text("a,b\n1,2\n")
    (root / "pipeline.py").write_text(_CUT_READ)
    agreement._seed(root, "demo/d")
    _placed(out, lambda: held.write_bytes(body))
    held.chmod(0)

    _, ran = _agreed(root)

    assert ran["demo/d"].outcome == "skip"
    assert "demo/p/cut@x" in _removed(ran)
    assert sorted(os.listdir(out)) == ["f.csv"]


def _helper_into_the_instance(demo: pathlib.Path) -> str:
    """The sidecar's link names demo/n/sub@x's own meta.txt.pvt."""
    del demo
    return "n/sub@x/meta.txt.pvt"


def _helper_through_a_link_in_the_instance(demo: pathlib.Path) -> str:
    """The sidecar's link names the link hop in demo/n/sub@x, which names data/demo/n/meta-record
    outside the instance: what the whole resolution reaches stays, but a link on the way goes
    with the instance."""
    (demo / "n" / "meta-record").write_text(_META_PVT)
    instance = demo / "n" / "sub@x"
    _placed(instance, lambda: (instance / "hop").symlink_to("../meta-record"))
    return "n/sub@x/hop"


@pytest.mark.parametrize(
    "link",
    [
        pytest.param(_helper_into_the_instance, id="into-the-instance"),
        pytest.param(_helper_through_a_link_in_the_instance, id="through-a-link-in-it"),
    ],
)
def test_a_sidecar_linked_through_an_instance_the_start_removes_refuses_the_restore(
    tmp_path: pathlib.Path, link: Callable[[pathlib.Path], str]
) -> None:
    """demo/n/sub was mapped over key x, and demo/n/sub@x wrote data/demo/n/sub@x holding
    meta.txt and its member meta.txt.pvt; demo/n/sub is now plain. demo/s's output
    data/demo/s.yaml is missing under its matching lock, and the user's data/demo/s.yaml.pvt is
    a symlink whose resolution goes through demo/n/sub@x (``link``), to a ``.pvt`` naming
    meta.txt. The run's start removes demo/n/sub@x, so the sidecar dangles, may track demo/s's
    output, and the restore refuses (``OutputOwnershipError``): every prediction reads the
    sidecar as that removal leaves it and foresees the refusal in the run's words."""
    root = _project(tmp_path, _SUB_PVT_MAPPED, {"x": 1})
    demo = root / "data" / "demo"
    (output,) = [path for path in demo.glob("s.*") if path.suffix != ".pvt"]
    output.unlink()
    (demo / "meta.txt").write_text("m\n")
    sidecar = output.with_name(output.name + ".pvt")
    sidecar.symlink_to(link(demo))
    assert sidecar.read_text() == _META_PVT
    (root / "pipeline.py").write_text(_SUB_PVT_PLAIN)

    predicted, ran = _agreed(root)

    event = _assert_worded_as_the_run(predicted, ran, "demo/s")
    assert (event["outcome"], event["status"]) == ("restore", "failed"), event
    assert "demo/n/sub@x" in _removed(ran)
    assert not os.path.lexists(output)
    assert sidecar.is_symlink() and not sidecar.exists()


def test_an_orphan_holding_an_orphan_the_start_removes_goes_at_its_expansion(
    tmp_path: pathlib.Path,
) -> None:
    """p/t is mapped over p/plan, whose plan held key k and now holds m: p/t@k is left, its
    output data/p/t@k holding own.yaml. u, mapped in a pipeline named p/t@k, wrote
    data/p/t@k/u@j, inside it, holding u@j's member meta.pvt; u is now plain. p/look, mapped
    over p/plan, reads data/p/t@k/own.yaml. The run's start removes p/t@k/u@j, so the removal
    of p/t@k at p/t's expansion finds no ``.pvt`` that is not its own, removes it, and p/look@m
    cannot run. Every prediction checks that removal on the workspace the first one leaves, so
    it decides p/look@m as the run does and names both removals."""
    root = _project(tmp_path, _T_ALONE, {"k": 1})
    _plan(root, {"m": 1})
    agreement._seed(root, "p/plan")
    _plan(root, {"j": 1}, "inner.yaml")
    (root / "pipeline.py").write_text(_T_NESTED)
    agreement._seed(root, "p/t@k/u")
    outer = root / "data" / "p" / "t@k"
    assert (outer / "own.yaml").is_file()
    assert (outer / "u@j" / "meta.pvt").is_file()
    (root / "pipeline.py").write_text(_T_LOOKS)

    predicted, ran = _agreed(root)

    assert ran["p/look@m"].outcome == "cannot_run"
    assert _removed(ran) == ["p/t@k", "p/t@k/u@j"]
    assert _foreseen_removals(predicted) == dict.fromkeys(("dry_run", "status"), _removed(ran))
    assert not os.path.lexists(outer)


def _helper_a_file_where_its_directory_goes(directory: pathlib.Path) -> None:
    """The user's file stands where f's output directory goes."""
    directory.rmdir()
    directory.write_text("the user's file\n")


def _helper_its_directory_unwritable(directory: pathlib.Path) -> None:
    """f's output directory stands, empty, at mode 0555."""
    directory.chmod(0o555)


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(_helper_a_file_where_its_directory_goes, id="a-file-there"),
        pytest.param(
            _helper_its_directory_unwritable,
            id="its-directory-unwritable",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root writes in a directory whatever its mode"
            ),
        ),
    ],
)
def test_an_output_inside_an_orphan_the_start_removes_restores_past_what_the_orphan_held(
    tmp_path: pathlib.Path, block: Callable[[pathlib.Path], None]
) -> None:
    """q/T was mapped over key x, and q/T@x wrote data/q/T@x holding own.txt; q/T is now plain.
    Stage f of a pipeline named q/T@x writes data/q/T@x/f/a.txt and b.txt, which are missing
    under its matching lock, and what stands at data/q/T@x/f blocks their restore (``block``).
    The run's start removes data/q/T@x whole, that entry with it, so f's restore makes its
    directory again and passes: every prediction checks the restore on the workspace the
    removal leaves and foresees no failure, in the run's words."""
    root = _project(tmp_path, _Q_MAPPED, {"x": 1})
    (root / "pipeline.py").write_text(_Q_NESTED)
    agreement._seed(root, "q/T@x/f")
    directory = root / "data" / "q" / "T@x" / "f"
    for name in ("a.txt", "b.txt"):
        (directory / name).unlink()
    block(directory)

    predicted, ran = _agreed(root)

    event = _assert_worded_as_the_run(predicted, ran, "q/T@x/f")
    assert (event["outcome"], event["status"] != "failed") == ("restore", True), event
    assert "q/T@x" in _removed(ran)
    assert [(directory / name).read_text() for name in ("a.txt", "b.txt")] == ["a\n", "b\n"]
    assert not (root / "data" / "q" / "T@x" / "own.txt").exists()
