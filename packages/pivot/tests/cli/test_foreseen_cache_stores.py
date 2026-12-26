from __future__ import annotations

import functools
import json
import os
import shutil
from typing import TYPE_CHECKING, Any, cast

import anyio
import pytest
import yaml

from pivot import types
from pivot.storage import cache, listing
from tests import helpers, owner_access
from tests.cli import test_skip_decision_agreement as agreement
from tests.storage import test_cache_tree_links as tree_links

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Collection

    from _pytest.mark import ParameterSet

type _Decision = tuple[str, str | None]
type _Decisions = dict[str, _Decision]

_LEGACY_DIR_HASH = "0123456789abcdef"

_STEP9_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, incremental, stage


@stage
def a() -> Annotated[dict[str, str], directory]:
    return {"one.txt": "one\\n", "two.txt": "two\\n"}


class BOut(TypedDict):
    files: Annotated[dict[str, str], directory]
    log: Annotated[str, incremental]


@stage
def b(previous: str) -> BOut:
    return {"files": {"one.txt": "one\\n", "two.txt": "two\\n"}, "log": previous + "seed\\n"}


with Pipeline("s9") as pipeline:
    a()
    b(previous=pipeline.previous("log"))
"""

_STEP4_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a() -> Annotated[dict[str, str], directory]:
    return {"value.txt": "1", "fake.pvt": "path: value.txt\\nhash: abcdef0000000001\\nsize: 1\\n"}


@stage
def b() -> Annotated[dict[str, str], directory]:
    return {"value.txt": "1", "fake.pvt": "path: value.txt\\nhash: abcdef0000000001\\nsize: 1\\n"}


with Pipeline("s4") as pipeline:
    a()
    b()
"""

_EMPTY_LINK_PIPELINE = """\
import pathlib
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Made(TypedDict):
    note: str
    parts: Annotated[dict[str, str], directory]


@stage
def s(raw: str) -> Made:
    return {"note": raw.upper(), "parts": {"x.txt": raw}}


@stage
def d(note: str, folder: pathlib.Path) -> str:
    return note + ":" + ",".join(sorted(entry.name for entry in folder.iterdir()))


with Pipeline("hi") as pipeline:
    made = s(pipeline.input("raw.txt", t=str))
    d(made.note, pipeline.input("links", t=pathlib.Path))
"""

_WAITING_TEMPLATE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def q(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{key}.yaml": {"value": value} for key, value in entries.items()}


@stage
def a() -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"x.yaml": {"value": 1}}


@stage
def m(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {"leaf.txt": "shared\\n"}


@stage
def l(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {"leaf.txt": "shared\\n"}


with Pipeline("wi") as pipeline:
    ready = a()
    l(pipeline.map(ready))
    m(pipeline.map(q(pipeline.input("plan.yaml", t=dict[str, int]))))
"""


def _helper_load_lock_yaml(stages_dir: pathlib.Path, stage_name: str) -> dict[str, Any]:
    return cast("dict[str, Any]", yaml.safe_load((stages_dir / f"{stage_name}.lock").read_text()))


def _helper_lock_records(data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    return cast("dict[str, list[dict[str, Any]]]", data.get("records") or data)


def _helper_output_listing_path(
    stages_dir: pathlib.Path, stage_name: str, entry: dict[str, Any]
) -> pathlib.Path:
    return listing.output_listing_path(
        stages_dir, types.ArtifactIdentity(stage_name, entry.get("key"))
    )


def _helper_dir_output_entry(stages_dir: pathlib.Path, stage_name: str) -> dict[str, Any]:
    records = _helper_lock_records(_helper_load_lock_yaml(stages_dir, stage_name))
    (entry,) = [item for item in records["outs"] if "listing" in item]
    return entry


def _helper_rewrite_older_lock(
    root: pathlib.Path, stage_name: str, *, empty_outs: bool = False
) -> list[str]:
    """Keep inline listings out of the cache until the command under test reads the lock."""
    stages_dir = root / ".pivot" / "stages"
    files_dir = root / ".pivot" / "cache" / "files"
    lock_path = stages_dir / f"{stage_name}.lock"
    data = _helper_load_lock_yaml(stages_dir, stage_name)
    data.update(data.pop("records", {}))
    data["schema_version"] = 2
    replaced = list[str]()
    for list_key in ("deps", "outs"):
        for entry in data[list_key]:
            if "listing" not in entry:
                continue
            listing_hash = cast("str", entry["listing"])
            replaced.append(listing_hash)
            beside = _helper_output_listing_path(stages_dir, stage_name, entry)
            content = (
                beside.read_bytes()
                if list_key == "outs" and beside.is_file()
                else cache.get_cache_path(files_dir, listing_hash).read_bytes()
            )
            assert listing.digest(content) == listing_hash
            members = listing.decode(content)
            for key in ("listing", "nfiles", "size"):
                entry.pop(key, None)
            entry["hash"] = _LEGACY_DIR_HASH
            if empty_outs and list_key == "outs":
                entry["manifest"] = []
                entry["empty_dirs"] = []
            else:
                entry["manifest"] = [dict(member) for member in members["files"]]
                entry["empty_dirs"] = list(members["empty_dirs"])
            if list_key == "outs" and beside.is_file():
                beside.unlink()
    proof = stages_dir / f"{stage_name}.incremental"
    if proof.is_file():
        proof.unlink()
    lock_path.write_text(yaml.safe_dump(data, sort_keys=False))
    return replaced


def _helper_remove_path(path: pathlib.Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        owner_access.restore_owner_access(path)
        shutil.rmtree(path)


def _helper_copy_project(source: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    helpers.copy_tree(source, target)
    for link in target.rglob("*"):
        if link.is_symlink():
            assert not link.resolve().is_relative_to(source), f"{link} still points into its seed"
    return target


def _helper_predict_api(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    del home
    return {row["stage"]: (row["outcome"], row["run_key"]) for row in agreement._api_rows(root)}


def _helper_predict_status(
    root: pathlib.Path, home: pathlib.Path, *, extra: tuple[str, ...] = ()
) -> _Decisions:
    proc = helpers.run_pivot(root, home, "status", *extra, "--json")
    _ = helpers.ok(proc)
    return {
        row["name"]: (row["outcome"], row["run_key"])
        for row in json.loads(proc.stdout)["stages"]
        if row["status"] != "orphaned"
    }


def _helper_predict_explain_text(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    proc = helpers.run_pivot(root, home, "repro", "--explain")
    _ = helpers.ok(proc)
    return {
        name: (seen.outcome, seen.run_key)
        for name, seen in agreement._text_rows(proc.stderr).items()
    }


def _helper_predict_dry_run(
    root: pathlib.Path, home: pathlib.Path, *, extra: tuple[str, ...] = ()
) -> _Decisions:
    proc = helpers.run_pivot(root, home, "repro", *extra, "--dry-run", "--json")
    _ = helpers.ok(proc)
    stages = cast("dict[str, dict[str, Any]]", json.loads(proc.stdout)["stages"])
    return {name: (row["outcome"], row["run_key"]) for name, row in stages.items()}


def _helper_predict_rpc(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    del home
    with agreement._loaded(root) as pipeline:
        stages = [row["stage"] for row in agreement._api_rows(root)]
        return {
            name: (row["outcome"], row["run_key"])
            for name, row in anyio.run(agreement._rpc_rows, pipeline, stages).items()
        }


def _helper_run_repro(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    proc = helpers.run_pivot(root, home, "repro", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return {
        event["stage"]: (event["outcome"], event["run_key"])
        for event in helpers.jsonl_events(proc.stdout)
        if event["type"] == "stage_complete"
    }


_PREDICTIONS: dict[str, Callable[[pathlib.Path, pathlib.Path], _Decisions]] = {
    "status": _helper_predict_status,
    "status_explain": functools.partial(_helper_predict_status, extra=("--explain",)),
    "explain_text": _helper_predict_explain_text,
    "dry_run": _helper_predict_dry_run,
    "leave_out": functools.partial(_helper_predict_dry_run, extra=("--all", "--keep-going")),
    "api": _helper_predict_api,
    "rpc": _helper_predict_rpc,
}
"""Each prediction of the run, by name: `status --json`, `status --explain --json`, `--explain`,
`--dry-run --json`, the leave-out dry run, `stage_decisions` and the RPC."""


def _helper_all_predictions(
    origin: pathlib.Path,
    scratch: pathlib.Path,
    surfaces: Collection[str],
    *,
    missing_key: str,
    dangling_link: str | None = None,
) -> dict[str, _Decisions]:
    """Each prediction of ``surfaces`` (of ``_PREDICTIONS``). Use private copies so one
    surface's write cannot supply another's missing object."""
    predicted = dict[str, _Decisions]()
    for name, predict in _PREDICTIONS.items():
        if name not in surfaces:
            continue
        case_dir = scratch / f"surface-{name}"
        root = _helper_copy_project(origin, case_dir / "project")
        home = case_dir / "home"
        home.mkdir()
        cache_root = root / ".pivot" / "cache"
        before = tree_links._helper_cache_entries(cache_root)
        predicted[name] = predict(root, home)
        assert tree_links._helper_cache_entries(cache_root) == before, (
            f"{name} modified .pivot/cache"
        )
        assert not cache.get_cache_path(cache_root / "files", missing_key).exists(), name
        if dangling_link is not None:
            link = root / dangling_link
            assert link.is_symlink() and not link.exists(), f"{name} resolved {dangling_link}"
    return predicted


# The directory of the seed projects every xdist worker of the session shares
_SEEDS = "foreseen-cache-store-seeds"


def _helper_seed_built(
    directory: pathlib.Path, build: Callable[[pathlib.Path, pathlib.Path], object]
) -> dict[str, Any]:
    """The project ``build`` makes in ``directory``, as ``helpers.git_project`` lays it out."""
    directory.mkdir()
    build(*helpers.git_project(directory))
    return {}


def _helper_seed(
    tmp_path_factory: pytest.TempPathFactory,
    key: str,
    build: Callable[[pathlib.Path, pathlib.Path], object],
) -> pathlib.Path:
    """The root of the project ``build`` makes, built once a session for every xdist worker
    (``helpers.built_once``); each test copies it (``_helper_copy_project``)."""
    directory = helpers.shared_directory(tmp_path_factory, _SEEDS) / key
    helpers.built_once(directory, functools.partial(_helper_seed_built, build=build))
    return directory / "project"


def _helper_run_pipeline(code: str, root: pathlib.Path, home: pathlib.Path) -> None:
    """``code`` as the project's pipeline, run whole."""
    (root / "pipeline.py").write_text(code)
    _ = helpers.ok(helpers.run_pivot(root, home, "repro"))


def _helper_empty_link(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_EMPTY_LINK_PIPELINE`` run whole, with the link data/raw/links/e to the cache's object of
    the empty bytes."""
    (root / "pipeline.py").write_text(_EMPTY_LINK_PIPELINE)
    (root / "data" / "raw" / "links").mkdir(parents=True)
    (root / "data" / "raw" / "raw.txt").write_text("a\n")
    (root / "data" / "raw" / "links" / "f.txt").write_text("f\n")
    obj = cache.get_cache_path(root / ".pivot" / "cache" / "files", listing.digest(b""))
    obj.parent.mkdir(parents=True, exist_ok=True)
    obj.write_bytes(b"")
    obj.chmod(0o444)
    link = root / "data" / "raw" / "links" / "e"
    link.symlink_to(os.path.relpath(obj, link.parent))
    _ = helpers.ok(helpers.run_pivot(root, home, "repro"))


def _helper_waiting_template(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_WAITING_TEMPLATE_PIPELINE`` over the plan {k: 1}, with one worker, run whole."""
    (root / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 1\n")
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text("k: 1\n")
    _helper_run_pipeline(_WAITING_TEMPLATE_PIPELINE, root, home)


@pytest.fixture(scope="module")
def seeded_start_projects(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pathlib.Path]:
    return {
        fixture_name: _helper_seed(
            tmp_path_factory, fixture_name, functools.partial(_helper_run_pipeline, code)
        )
        for fixture_name, code in (("s9", _STEP9_PIPELINE), ("s4", _STEP4_PIPELINE))
    }


@pytest.fixture(scope="module")
def seeded_empty_link_project(tmp_path_factory: pytest.TempPathFactory) -> tuple[pathlib.Path, str]:
    return _helper_seed(tmp_path_factory, "empty-link", _helper_empty_link), listing.digest(b"")


@pytest.fixture(scope="module")
def seeded_waiting_template_project(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    return _helper_seed(tmp_path_factory, "waiting-template", _helper_waiting_template)


# The predictions each case reads in the normal test job, by its node name: one each, so between
# them the regression rows read the five commands and the controls the two in-process surfaces
_PARTS: dict[str, tuple[str, ...]] = {
    "test_start_step_inline_listing_store_reaches_decision_walk[step9-missing-listing]": (
        "leave_out",
    ),
    "test_start_step_inline_listing_store_reaches_decision_walk[step9-stale-listing]": ("dry_run",),
    "test_start_step_inline_listing_store_reaches_decision_walk[step9-current-lock-control]": (
        "rpc",
    ),
    "test_start_step_inline_listing_store_reaches_decision_walk[step4-own-member-skip]": (
        "explain_text",
    ),
    "test_start_step_inline_listing_store_reaches_decision_walk[step4-current-lock-control]": (
        "api",
    ),
    "test_empty_inline_directory_listing_object_size_matches_empty_file_link"
    + "[empty-inline-listing]": ("status_explain",),
    "test_empty_inline_directory_listing_object_size_matches_empty_file_link"
    + "[nonempty-inline-listing-control]": ("rpc",),
    "test_waiting_template_instance_scan_does_not_publish_older_lock_listing_early"
    + "[older-inline-lock]": ("status",),
    "test_waiting_template_instance_scan_does_not_publish_older_lock_listing_early"
    + "[current-lock-control]": ("api",),
}

# The full grid: each case, on every prediction
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every prediction
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The predictions the case of ``request`` reads: every one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else its part (``_PARTS``)."""
    case = request.node.name
    return tuple(_PREDICTIONS) if case in _SEEDED else _PARTS[case]


_START_CASES: list[ParameterSet] = [
    pytest.param("s9", True, False, "restore", id="step9-missing-listing"),
    pytest.param("s9", True, True, "restore", id="step9-stale-listing"),
    pytest.param("s9", False, False, "run", id="step9-current-lock-control"),
    pytest.param("s4", True, False, "restore", id="step4-own-member-skip"),
    pytest.param("s4", False, False, "run", id="step4-current-lock-control"),
]


@pytest.mark.parametrize(
    ("fixture_name", "older_b", "stale_a_listing", "expected_a_outcome"), _START_CASES
)
def test_start_step_inline_listing_store_reaches_decision_walk(
    seeded_start_projects: dict[str, pathlib.Path],
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    fixture_name: str,
    older_b: bool,
    stale_a_listing: bool,
    expected_a_outcome: str,
) -> None:
    """A later lock's start-step store must be available to an earlier output restore."""
    origin = _helper_copy_project(seeded_start_projects[fixture_name], tmp_path / "origin")
    stage_a, stage_b = f"{fixture_name}/a", f"{fixture_name}/b"
    stages_dir = origin / ".pivot" / "stages"
    files_dir = origin / ".pivot" / "cache" / "files"

    a_entry = _helper_dir_output_entry(stages_dir, stage_a)
    b_entry = _helper_dir_output_entry(stages_dir, stage_b)
    listing_hash = cast("str", a_entry["listing"])
    assert b_entry["listing"] == listing_hash, "A and B must share the same directory listing hash"
    listing_obj = cache.get_cache_path(files_dir, listing_hash)
    members = listing.decode(listing_obj.read_bytes())

    if older_b:
        _ = _helper_rewrite_older_lock(origin, stage_b)
    a_listing = _helper_output_listing_path(stages_dir, stage_a, a_entry)
    if stale_a_listing:
        stale_members: listing.DirListing = {
            "files": members["files"][:-1],
            "empty_dirs": members["empty_dirs"],
        }
        stale_bytes = listing.encode(stale_members)
        assert listing.digest(stale_bytes) != listing_hash, "stale listing must differ from H"
        a_listing.write_bytes(stale_bytes)
    else:
        a_listing.unlink()

    # A fresh clone has no local run-cache rows to supply H by a different path.
    _helper_remove_path(origin / ".pivot" / "state.lmdb")
    listing_obj.unlink()
    a_output = origin / cast("str", a_entry["path"])
    b_output = origin / cast("str", b_entry["path"])
    _helper_remove_path(a_output)

    assert not listing_obj.exists(), "H must be absent from cache before commands"
    assert not a_output.exists() and not a_output.is_symlink(), "A's output must be absent"
    assert b_output.is_dir(), "B's output must be present"
    for member in members["files"]:
        assert cache.get_cache_path(files_dir, member["hash"]).is_file(), (
            f"member {member['relpath']} must remain cached"
        )

    predicted = _helper_all_predictions(
        origin, tmp_path, _surfaces(request), missing_key=listing_hash
    )

    run_dir = tmp_path / "run"
    run_root = _helper_copy_project(origin, run_dir / "project")
    run_home = run_dir / "home"
    run_home.mkdir()
    ran = _helper_run_repro(run_root, run_home)

    assert ran[stage_a][0] == expected_a_outcome, (
        f"repro/{stage_a} expected {expected_a_outcome}, got {ran[stage_a]}"
    )
    assert ran[stage_b][0] == "skip", f"repro/{stage_b} expected skip, got {ran[stage_b]}"
    assert cache.get_cache_path(run_root / ".pivot" / "cache" / "files", listing_hash).is_file(), (
        "repro must leave H stored in the cache"
    )
    assert (run_root / cast("str", a_entry["path"])).is_dir(), "repro must restore or produce A"

    for surface, rows in predicted.items():
        if surface != "rpc":
            names = list(rows)
            assert names.index(stage_a) < names.index(stage_b), (
                f"{surface} must decide {stage_a} before {stage_b}: {names}"
            )
    assert predicted == dict.fromkeys(predicted, ran)


_EMPTY_LINK_CASES: list[ParameterSet] = [
    pytest.param(True, "skip", id="empty-inline-listing"),
    pytest.param(False, "run", id="nonempty-inline-listing-control"),
]


@pytest.mark.parametrize(("empty_inline", "expected_d_outcome"), _EMPTY_LINK_CASES)
def test_empty_inline_directory_listing_object_size_matches_empty_file_link(
    seeded_empty_link_project: tuple[pathlib.Path, str],
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    empty_inline: bool,
    expected_d_outcome: str,
) -> None:
    """An inline listing's stored bytes give a dependency link its size and directory hash."""
    seed_root, h0 = seeded_empty_link_project
    origin = _helper_copy_project(seed_root, tmp_path / "origin")
    stages_dir = origin / ".pivot" / "stages"
    files_dir = origin / ".pivot" / "cache" / "files"

    d_records = _helper_lock_records(_helper_load_lock_yaml(stages_dir, "hi/d"))
    (links_dep,) = [entry for entry in d_records["deps"] if "listing" in entry]
    links_members = listing.decode(
        cache.get_cache_path(files_dir, cast("str", links_dep["listing"])).read_bytes()
    )["files"]
    assert [(m["hash"], m["size"]) for m in links_members if m["relpath"] == "e"] == [(h0, 0)], (
        f"seeded hi/d lock must record e at (H0, 0): {links_members}"
    )
    assert [m["relpath"] for m in links_members] == ["e", "f.txt"]

    s_entry = _helper_dir_output_entry(stages_dir, "hi/s")
    replaced = _helper_rewrite_older_lock(origin, "hi/s", empty_outs=empty_inline)
    parts_dir = origin / cast("str", s_entry["path"])
    if empty_inline:
        for member in parts_dir.iterdir():
            member.unlink()
    for old_hash in replaced:
        cache.get_cache_path(files_dir, old_hash).unlink(missing_ok=True)
    h0_obj = cache.get_cache_path(files_dir, h0)
    h0_obj.unlink()

    link = origin / "data" / "raw" / "links" / "e"
    assert link.is_symlink() and not link.exists(), "dependency link e must dangle before commands"
    assert not h0_obj.exists(), "H0 must be absent from cache before commands"
    assert sorted(p.name for p in parts_dir.iterdir()) == ([] if empty_inline else ["x.txt"])

    predicted = _helper_all_predictions(
        origin, tmp_path, _surfaces(request), missing_key=h0, dangling_link="data/raw/links/e"
    )

    run_dir = tmp_path / "run"
    run_root = _helper_copy_project(origin, run_dir / "project")
    run_home = run_dir / "home"
    run_home.mkdir()
    ran = _helper_run_repro(run_root, run_home)

    assert ran["hi/s"][0] == "skip", f"repro/hi/s expected skip, got {ran['hi/s']}"
    assert ran["hi/d"][0] == expected_d_outcome, (
        f"repro/hi/d expected {expected_d_outcome}, got {ran['hi/d']}"
    )
    run_h0 = cache.get_cache_path(run_root / ".pivot" / "cache" / "files", h0)
    run_link = run_root / "data" / "raw" / "links" / "e"
    if empty_inline:
        assert run_h0.is_file() and run_h0.stat().st_size == 0, "repro must store size-0 H0"
        assert run_link.exists(), "link e must resolve after repro stores H0"
    else:
        assert not run_h0.exists(), "control repro must leave H0 absent"
        assert run_link.is_symlink() and not run_link.exists(), "control link e must stay dangling"

    assert predicted == dict.fromkeys(predicted, ran)


_WAITING_CASES: list[ParameterSet] = [
    pytest.param(True, id="older-inline-lock"),
    pytest.param(False, id="current-lock-control"),
]


@pytest.mark.parametrize("older_instance_lock", _WAITING_CASES)
def test_waiting_template_instance_scan_does_not_publish_older_lock_listing_early(
    seeded_waiting_template_project: pathlib.Path,
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    older_instance_lock: bool,
) -> None:
    """A waiting map must not publish a kept instance's inline listing before its settle."""
    origin = _helper_copy_project(seeded_waiting_template_project, tmp_path / "origin")
    stages_dir = origin / ".pivot" / "stages"
    files_dir = origin / ".pivot" / "cache" / "files"
    instance = "wi/m@k"
    later = "wi/l@x"
    m_entry = _helper_dir_output_entry(stages_dir, instance)
    l_entry = _helper_dir_output_entry(stages_dir, later)
    listing_hash = cast("str", l_entry["listing"])
    assert m_entry["listing"] == listing_hash
    listing_obj = cache.get_cache_path(files_dir, listing_hash)
    members = listing.decode(listing_obj.read_bytes())
    if older_instance_lock:
        _ = _helper_rewrite_older_lock(origin, instance)
    _helper_output_listing_path(stages_dir, later, l_entry).unlink()
    _helper_remove_path(origin / ".pivot" / "state.lmdb")
    listing_obj.unlink()
    _helper_remove_path(origin / cast("str", l_entry["path"]))
    # The key stays planned: expansion must not read its lock as an orphan's.
    (origin / "data" / "raw" / "plan.yaml").write_text("k: 2\n")
    assert not listing_obj.exists()
    assert not (origin / cast("str", l_entry["path"])).exists()
    assert (origin / cast("str", m_entry["path"])).is_dir()
    for member in members["files"]:
        assert cache.get_cache_path(files_dir, member["hash"]).is_file()
    predicted = _helper_all_predictions(
        origin, tmp_path, _surfaces(request), missing_key=listing_hash
    )

    run_dir = tmp_path / "run"
    run_root = _helper_copy_project(origin, run_dir / "project")
    run_home = run_dir / "home"
    run_home.mkdir()
    proc = helpers.run_pivot(run_root, run_home, "repro", "--json")
    _ = helpers.ok(proc)
    events = helpers.jsonl_events(proc.stdout)
    ran = {
        event["stage"]: (event["outcome"], event["run_key"])
        for event in events
        if event["type"] == "stage_complete"
    }
    assert {name: outcome for name, (outcome, _) in ran.items()} == {
        "wi/a": "skip",
        "wi/q": "run",
        later: "run",
        instance: "run",
    }
    completed_l = next(
        i for i, e in enumerate(events) if e["type"] == "stage_complete" and e["stage"] == later
    )
    expanded_m = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "stages_expanded" and e["template"] == "wi/m"
    )
    started_m = next(
        i for i, e in enumerate(events) if e["type"] == "stage_start" and e["stage"] == instance
    )
    assert expanded_m < completed_l < started_m
    assert {surface: rows["wi/m"] for surface, rows in predicted.items()} == dict.fromkeys(
        predicted, ("waits", None)
    )
    assert {surface: rows[later] for surface, rows in predicted.items()} == dict.fromkeys(
        predicted, ran[later]
    )
    assert {surface: rows["wi/q"] for surface, rows in predicted.items()} == dict.fromkeys(
        predicted, ran["wi/q"]
    )


def test_foreseen_cache_store_parts_cover_every_prediction() -> None:
    """Each case of the tests that predict has a part (``_PARTS``), and each part is a part of
    the predictions (``_PREDICTIONS``), never empty; between them the parts hold every
    prediction. A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)
    cases = {
        f"{test.__name__}[{param.id}]"
        for test, params in (
            (test_start_step_inline_listing_store_reaches_decision_walk, _START_CASES),
            (
                test_empty_inline_directory_listing_object_size_matches_empty_file_link,
                _EMPTY_LINK_CASES,
            ),
            (
                test_waiting_template_instance_scan_does_not_publish_older_lock_listing_early,
                _WAITING_CASES,
            ),
        )
        for param in params
    }

    assert set(_PARTS) == cases
    for case, part in _PARTS.items():
        assert part and set(part) <= set(_PREDICTIONS), case
    assert {surface for part in _PARTS.values() for surface in part} == set(_PREDICTIONS)
    assert outside is None, outside
