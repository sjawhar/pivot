from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any

from pivot import api, discovery, fingerprint

if TYPE_CHECKING:
    import collections.abc

# The same executable module serves pytest and the independent base/head c-r2 runner.
ROW7 = {
    "row7-closures": """from pivot import Pipeline, stage


def _make(n):
    def h(x=n):
        return x

    return h


_H1 = _make(1)
_H2 = _make(2)


@stage
def result() -> str:
    return str(_H1()) + ":" + str(_H2())


with Pipeline("row7") as pipeline:
    result()
""",
    "row7-equal-cell-closures-frozenset": """import functools

from pivot import Pipeline, stage


def _make(n):
    def h():
        return n

    return h


def _collect(holders):
    return sum(h() for h in holders)


_BOUND = functools.partial(_collect, frozenset((_make(1), _make(1))))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("row7") as pipeline:
    result()
""",
    "row7-property": """from pivot import Pipeline, stage


class C:
    def __init__(self):
        self._x = 1

    @property
    def x(self):
        return self._x

    @x.setter
    def x(self, value):
        self._x = value


@stage
def result() -> str:
    c = C()
    c.x = 5
    return str(c.x)


with Pipeline("row7") as pipeline:
    result()
""",
    "row7-singledispatchmethod": """import functools

from pivot import Pipeline, stage


class Fmt:
    @functools.singledispatchmethod
    def show(self, value, verbose=False):
        return "other"

    @show.register
    def _(self, value: int, verbose=False):
        return "int" + ("!" if verbose else "")

    @show.register
    def _(self, value: str, verbose=False):
        return "str" + ("!" if verbose else "")


@stage
def result() -> str:
    return Fmt().show(1) + ":" + Fmt().show("x")


with Pipeline("row7") as pipeline:
    result()
""",
}

NO_SHARED_KEY = """import functools

import pydantic

from pivot import Pipeline, stage

SCALE = 3


class Config(pydantic.BaseModel):
    factor: int = 2


class Settings:
    SCALE = 5

    def scaled(self, x):
        return x * self.SCALE


def _add(x, y=1):
    return x + y


_ADD_TWO = functools.partial(_add, y=2)


def _helper(x=4):
    return _ADD_TWO(x) * SCALE


@stage
def result() -> str:
    return str(_helper() + Config().factor + Settings().scaled(1) + Settings.SCALE)


with Pipeline("plain") as pipeline:
    result()
"""

CACHED_HELPER = """import functools

from pivot import Pipeline, stage


@functools.cache
def _impl(x):
    return x + 1


@stage
def result() -> str:
    return str(_impl(1))


with Pipeline("cached") as pipeline:
    result()
"""

EXTRA_KEYWORD_DEFAULT = """from pivot import Pipeline, stage


def _helper():
    return 1


_helper.__kwdefaults__ = {"extra": 2}


@stage
def result() -> str:
    return str(_helper())


with Pipeline("kwextra") as pipeline:
    result()
"""

OWNER_TWO_SITES = """from pivot import Pipeline, stage


class Config:
    SCALE = 1

    def scaled(self, x):
        return x * self.SCALE


_FIRST = Config


class Config:
    SCALE = 1


@stage
def result() -> str:
    return str(_FIRST().scaled(1)) + ":" + str(_FIRST.SCALE) + ":" + str(Config.SCALE)


with Pipeline("owners") as pipeline:
    result()
"""

# Stays empty under Verification v12: a corpus stage that meets R1's condition (two distinct
# objects under one key whose observations differ) fails c-r2 and goes to BET-36's architect as a
# spec change, never into this list
# (dispatch://BET-36/comment/9fab8d99-c677-4a22-8f01-bd80be3e61ac item 3).
R2_EXCLUDED = dict[str, tuple[str, tuple[str, str]]]()

OWNER_OBJECTS = {
    "row7-property": {
        'owner:["pipeline","func:pipeline.C.x"]': ["vars(C)['x'].fget", "vars(C)['x'].fset"],
    },
    "row7-singledispatchmethod": {
        'owner:["pipeline","func:pipeline.Fmt._"]': [
            "vars(Fmt)['show'].dispatcher.registry[int]",
            "vars(Fmt)['show'].dispatcher.registry[str]",
        ],
    },
    "owner-two-sites": {
        'owner:["pipeline","class:pipeline.Config"]': ["_FIRST", "Config"],
    },
}


def _gen(repo: pathlib.Path) -> Any:
    """Load the benchmark generator, whose project inventory is the compatibility contract."""
    spec = importlib.util.spec_from_file_location("bet2642_gen", repo / "benchmarks" / "gen.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_stages(repo: pathlib.Path) -> dict[str, list[str]]:
    gen = _gen(repo)
    expected = dict[str, list[str]]()
    for name in gen.PROJECTS:
        if name == "multi":
            stages = [f"prep/s{i:02d}" for i in range(gen._PREP_STAGES)]
            for family in range(gen._FAMILIES):
                prefix = f"fam_{family:02d}"
                stages.append(f"{prefix}/b")
                stages += [
                    f"{prefix}/t{task:02d}_s{index:02d}"
                    for task in range(gen._TASKS)
                    for index in range(gen._TASK_STAGES)
                ]
        else:
            stages = [f"bench/{gen._fn(index)}" for index in range(int(name.rsplit("-", 1)[1]))]
        expected[name] = sorted(stages)
    expected["v0_11_3"] = ["fmt/count", "fmt/plan"]
    expected.update({name: ["row7/result"] for name in ROW7})
    expected["no-shared-key"] = ["plain/result"]
    expected["cached-helper"] = ["cached/result"]
    expected["extra-keyword-default"] = ["kwextra/result"]
    expected["owner-two-sites"] = ["owners/result"]
    return expected


def _git_init(root: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)


def build(
    repo: pathlib.Path,
    work: pathlib.Path,
    pivot: str,
    names: collections.abc.Collection[str] | None = None,
) -> dict[str, list[str]]:
    """Build only requested projects, but return the whole corpus's expected stage inventory."""
    gen = _gen(repo)
    for name in gen.PROJECTS:
        if names is None or name in names:
            root = work / name
            gen.write_project(name, root, pathlib.Path(pivot))
            _git_init(root)
    sources = {
        **ROW7,
        "no-shared-key": NO_SHARED_KEY,
        "cached-helper": CACHED_HELPER,
        "extra-keyword-default": EXTRA_KEYWORD_DEFAULT,
        "owner-two-sites": OWNER_TWO_SITES,
    }
    fixture = repo / "packages/pivot/tests/fixtures/v0_11_3_project/pipeline.py"
    sources["v0_11_3"] = fixture.read_text()
    for name, text in sources.items():
        if names is not None and name not in names:
            continue
        root = work / name
        root.mkdir(parents=True)
        _git_init(root)
        subprocess.run([pivot, "init"], cwd=root, check=True, stdout=subprocess.DEVNULL)
        (root / "pipeline.py").write_text(text)
    return expected_stages(repo)


def capture(root: pathlib.Path, mode: str) -> dict[str, dict[str, str]]:
    with api.project_scope(root):
        pipeline = discovery.discover_pipeline(
            project_root=root, all_pipelines=True, strict_all=True
        )
        assert pipeline is not None, root
        return {
            name: dict(
                sorted(
                    api.stage_fingerprint(
                        name, pipeline.get_stage(name), use_manifest_cache=mode != "warm"
                    ).manifest.items()
                )
            )
            for name in sorted(pipeline.list_stages())
        }


def digests(root: pathlib.Path, expressions: list[str]) -> list[str]:
    """Hash each object without allowing a persistent row for its shared name to answer."""
    with tempfile.TemporaryDirectory() as scratch:
        copy = pathlib.Path(scratch) / root.name
        shutil.copytree(root, copy, ignore=shutil.ignore_patterns("state.lmdb", "__pycache__"))
        with api.project_scope(copy):
            discovery.discover_pipeline(project_root=copy, all_pipelines=True, strict_all=True)
            namespace = vars(sys.modules["pipeline"])
            return [fingerprint.hash_function_ast(eval(text, namespace)) for text in expressions]


def twice(root: pathlib.Path) -> dict[str, list[dict[str, str]]]:
    with api.project_scope(root):
        pipeline = discovery.discover_pipeline(
            project_root=root, all_pipelines=True, strict_all=True
        )
        assert pipeline is not None, root
        found = dict[str, list[dict[str, str]]]()
        for name in sorted(pipeline.list_stages()):
            info = pipeline.get_stage(name)
            first = api.stage_fingerprint(name, info, use_manifest_cache=True).manifest
            fingerprint.flush_ast_hash_cache()
            fingerprint.flush_manifest_cache()
            again = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
            replayed = api.stage_fingerprint(name, info, use_manifest_cache=True).manifest
            found[name] = [dict(sorted(m.items())) for m in (first, again, replayed)]
        return found


def main() -> None:
    command = sys.argv[1]
    if command == "build":
        expected = build(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4])
        json.dump(expected, sys.stdout, sort_keys=True)
    elif command == "capture":
        json.dump(
            capture(pathlib.Path(sys.argv[2]).resolve(), sys.argv[3]), sys.stdout, sort_keys=True
        )
    elif command == "digests":
        json.dump(digests(pathlib.Path(sys.argv[2]).resolve(), sys.argv[3:]), sys.stdout)
    elif command == "twice":
        json.dump(twice(pathlib.Path(sys.argv[2]).resolve()), sys.stdout, sort_keys=True)
    else:
        raise SystemExit(f"unknown command {command!r}")


if __name__ == "__main__":
    main()
