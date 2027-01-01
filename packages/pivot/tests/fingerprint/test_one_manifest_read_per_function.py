"""The instances of a mapped stage share one function. Within one pass a stored manifest of it is
read in full once, and again after the run wrote to the workspace."""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING

import pytest
from tests import helpers

from pivot import Pipeline, discovery, fingerprint, project, registry
from pivot.storage import run_writes, state

if TYPE_CHECKING:
    import pathlib
    import types
    from collections.abc import Callable, Generator

_SOURCE = """\
LIMIT = 3


def cut(text):
    return text[:LIMIT]
"""

_STAGE_SOURCE = """\
from typing import Annotated

from pivot import StageParams, loaders, stage


class Loud(loaders.Text):
    def load(self, path):
        return super().load(path).upper()


class Size(StageParams):
    limit: int = 3


@stage
def cut(text: Annotated[str, loaders.Text()], size: Size) -> Annotated[str, loaders.Text()]:
    return text[: size.limit]
"""


@pytest.fixture
def root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[pathlib.Path, list[str]]]:
    """A project whose manifests are stored, and the stage of each full read of one."""
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    monkeypatch.setattr(fingerprint, "_producing_state_dir", lambda: tmp_path / ".pivot")
    full_read = fingerprint._read_manifest_cache
    read = list[str]()

    def counted(stage_name: str, func: object) -> dict[str, str] | None:
        read.append(stage_name)
        return full_read(stage_name, func)  # pyright: ignore[reportArgumentType] - the stage's function

    with state.StateDB(tmp_path / ".pivot") as db:
        monkeypatch.setattr(fingerprint, "_get_state_db", lambda: db)
        monkeypatch.setattr(fingerprint, "_read_manifest_cache", counted)
        yield tmp_path, read


@pytest.fixture
def stored(
    root: tuple[pathlib.Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> tuple[types.ModuleType, list[str]]:
    """A module whose function has a stored manifest for each of two stages, and the stage of each
    full read of one."""
    path, read = root
    source = path / "shared_cut.py"
    source.write_text(_SOURCE)
    loader = discovery._ProjectSourceLoader("shared_cut", str(source))
    spec = importlib.util.spec_from_file_location("shared_cut", source, loader=loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "shared_cut", module)
    loader.exec_module(module)
    for name in ("p/cut@a", "p/cut@b"):
        _ = fingerprint.get_stage_fingerprint_cached(name, module.cut)
    fingerprint.flush_manifest_cache()
    read.clear()
    return module, read


def test_second_stage_of_a_function_takes_the_answer_of_the_first(
    stored: tuple[types.ModuleType, list[str]],
) -> None:
    module, read = stored
    with fingerprint.fingerprint_pass():
        first = fingerprint.get_stage_fingerprint_cached("p/cut@a", module.cut)
        kept = dict(first)
        first["added"] = "by the caller"
        second, evidence = fingerprint.until_current(
            lambda: fingerprint.get_stage_fingerprint_cached("p/cut@b", module.cut)
        )

    assert read == ["p/cut@a"]
    assert second == kept, "what a caller adds to its manifest reaches no other stage"
    assert any(path.endswith("shared_cut.py") for path, _digest in evidence.read_files()), (
        "the second stage's attempt holds the evidence of the read that found the answer"
    )


def test_stages_that_share_an_answer_get_what_each_gets_alone(
    root: tuple[pathlib.Path, list[str]],
) -> None:
    """Three stages of one function differ in their name, parameters and input, and the one in the
    middle has a loader of its own. None of these is in the answer that they share, nor does one
    stage put it there: each one's fingerprint is what it is with no other stage asked."""
    path, read = root
    module = helpers.project_module(path, _STAGE_SOURCE, "shared_stage")
    infos = list[registry.RegistryStageInfo]()
    for name, limit, loader in (("a", 1, None), ("b", 2, module.Loud()), ("c", 3, None)):
        (path / f"{name}.txt").write_text("text")
        with Pipeline(name, root=path) as pipeline:
            module.cut(pipeline.input(f"{name}.txt", format=loader), module.Size(limit=limit))
        infos.append(pipeline.get_stage(f"{name}/cut"))
    alone = [registry.refresh_fingerprint(info)[0].manifest for info in infos]
    fingerprint.flush_manifest_cache()
    read.clear()

    for order in (infos, infos[::-1]):
        with fingerprint.fingerprint_pass():
            shared = {
                info["name"]: registry.refresh_fingerprint(info)[0].manifest for info in order
            }
        assert shared == {"a/cut": alone[0], "b/cut": alone[1], "c/cut": alone[2]}

    assert read == ["a/cut", "c/cut"], "in each order the first stage alone is read in full"
    assert infos[0]["params"] != infos[2]["params"]
    a, b, c = alone
    differ = {key for key in a.keys() | c.keys() if a.get(key) != c.get(key)}
    assert {key.partition(":")[0] for key in differ} == {"out", "wire"}, differ
    assert b.keys() - a.keys() - c.keys(), "its loader"


@pytest.mark.parametrize(
    "noted",
    [
        pytest.param(lambda: run_writes.disk_written(["data/p/cut.json"]), id="write-of-the-run"),
        pytest.param(run_writes.disk_changed, id="change-that-a-fingerprint-met"),
    ],
)
def test_constant_changed_in_this_process_is_seen_after_the_next_write(
    stored: tuple[types.ModuleType, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    noted: Callable[[], None],
) -> None:
    module, read = stored
    with fingerprint.fingerprint_pass():
        before = fingerprint.get_stage_fingerprint_cached("p/cut@a", module.cut)
        monkeypatch.setattr(module, "LIMIT", 4)
        noted()
        after = fingerprint.get_stage_fingerprint_cached("p/cut@b", module.cut)

    assert read == ["p/cut@a", "p/cut@b"]
    changed = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
    assert changed == {"const:shared_cut.LIMIT"}, changed


def test_each_pass_reads_in_full_again(stored: tuple[types.ModuleType, list[str]]) -> None:
    module, read = stored
    for _ in range(2):
        with fingerprint.fingerprint_pass():
            _ = fingerprint.get_stage_fingerprint_cached("p/cut@a", module.cut)

    assert read == ["p/cut@a", "p/cut@a"]
