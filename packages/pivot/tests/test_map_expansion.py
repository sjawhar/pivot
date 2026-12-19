"""Expanding mapped stages outside a run (``status.expand_current``), the rule every command uses.

A template expands only when its producer is current by the explain path, and then from the
listing the producer's lock records: the committed listing, else the cache's object. These tests
run a real pipeline in a temporary project, then expand as a command would.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Annotated, NoReturn, TypedDict

import pytest
import yaml

from pivot import compose, config, executor, expansion, loaders, project, stage_def, status
from pivot.config import io as config_io
from pivot.remote import config as remote_config
from pivot.storage import cache, workspace
from pivot.types import LockData, NoCommitRecord, Recovery, StageStatus

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    from pivot.types import DirHash


def _stage_plan(
    plan: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in plan.items()}


class _CutParams(stage_def.StageParams):
    factor: int = 1


def _stage_cut(entry: dict[str, int], params: _CutParams) -> dict[str, int]:
    return {"cut": entry["value"] * params.factor}


def _stage_build(cut: dict[str, int]) -> dict[str, int]:
    return {"built": cut["cut"] + 1000}


def _stage_final(build: dict[str, int]) -> dict[str, int]:
    return {"final": build["built"] * 2}


def _stage_report(final: dict[str, int]) -> dict[str, int]:
    return {"report": final["final"] + 1}


def _stage_twin(entry: dict[str, int]) -> dict[str, int]:
    return {"twin": entry["value"]}


class _Fields(TypedDict):
    _stage_y: dict[str, int]


def _stage_fields(entry: dict[str, int]) -> _Fields:
    return {"_stage_y": entry}


def _stage_y() -> dict[str, int]:
    return {"value": 0}


def _write_plan(root: pathlib.Path, plan: dict[str, int]) -> None:
    (root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (root / "data" / "raw" / "plan.yaml").write_text(yaml.safe_dump(plan))


def _chain(pipeline: compose.Pipeline) -> dict[str, int]:
    """Add to ``pipeline`` _stage_plan over input plan.yaml, _stage_cut mapped over its files and
    _stage_build over _stage_cut's instances; return _stage_build's output."""
    plan = compose.stage(_stage_plan)(pipeline.input("plan.yaml", t=dict[str, int]))
    cut = compose.stage(_stage_cut)(pipeline.map(plan), params=_CutParams())
    return compose.stage(_stage_build)(cut)


def _pipeline(root: pathlib.Path) -> compose.Pipeline:
    with compose.Pipeline("p", root=root) as pipeline:
        _chain(pipeline)
    return pipeline


def _composed(root: pathlib.Path) -> compose.Pipeline:
    """Pipeline report, whose _stage_final is mapped over the instances of pipeline p's
    _stage_build (``_chain``): walking report's handles reaches p/_stage_build before
    p/_stage_cut, which it is mapped over, and that before p/_stage_plan."""
    with compose.Pipeline("p", root=root) as prep:
        build = _chain(prep)
    with compose.Pipeline("report", root=root) as report:
        compose.stage(_stage_final)(build)
    return report


def _reentered(root: pathlib.Path) -> compose.Pipeline:
    """Pipeline alpha, _stage_plan and _stage_cut mapped over its files; then pipeline beta,
    _stage_build mapped over alpha/_stage_cut's instances and _stage_final over beta/
    _stage_build's; then alpha, re-entered with `with`, _stage_report mapped over beta/
    _stage_final's. Alpha registers beta's stages, which it reads, before its own: it lists
    beta/_stage_build before alpha/_stage_cut, which beta/_stage_build is mapped over."""
    with compose.Pipeline("alpha", root=root) as alpha:
        plan = compose.stage(_stage_plan)(alpha.input("plan.yaml", t=dict[str, int]))
        cut = compose.stage(_stage_cut)(alpha.map(plan), params=_CutParams())
    with compose.Pipeline("beta", root=root):
        final = compose.stage(_stage_final)(compose.stage(_stage_build)(cut))
    with alpha:
        compose.stage(_stage_report)(final)
    return alpha


def _nested(root: pathlib.Path) -> compose.Pipeline:
    """Pipeline alpha, _stage_plan, then _stage_cut and _stage_twin mapped over its files,
    whose `with` block holds pipeline beta's, _stage_build mapped over alpha/_stage_cut's
    instances, and then maps _stage_final over beta/_stage_build's. Alpha registers
    beta/_stage_build, which it reads, before its own stages, alpha/_stage_cut among them."""
    with compose.Pipeline("alpha", root=root) as alpha:
        plan = compose.stage(_stage_plan)(alpha.input("plan.yaml", t=dict[str, int]))
        cut = compose.stage(_stage_cut)(alpha.map(plan), params=_CutParams())
        compose.stage(_stage_twin)(alpha.map(plan))
        with compose.Pipeline("beta", root=root):
            build = compose.stage(_stage_build)(cut)
        compose.stage(_stage_final)(build)
    return alpha


def _every_instance(templates: list[str]) -> list[str]:
    """Each instance of each of mapped stages ``templates``, of keys a and b."""
    return [f"{template}@{key}" for template in templates for key in "ab"]


@pytest.fixture
def ran(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, compose.Pipeline]:
    """A project whose pipeline ran over keys a and b, in a fresh pipeline object."""
    root = set_project_root
    monkeypatch.chdir(root)
    _write_plan(root, {"a": 1, "b": 2})
    executor.run(pipeline=_pipeline(root))
    return root, _pipeline(root)


_CUTS = ["p/_stage_cut@a", "p/_stage_cut@b"]
_BUILDS = ["p/_stage_build@a", "p/_stage_build@b"]
_FINALS = ["report/_stage_final@a", "report/_stage_final@b"]


def _empty_cache(root: pathlib.Path) -> None:
    for directory, _dirs, names in os.walk(root / ".pivot" / "cache" / "files"):
        os.chmod(directory, 0o755)
        for name in names:
            os.unlink(os.path.join(directory, name))


def test_a_current_producer_expands_every_template(
    ran: tuple[pathlib.Path, compose.Pipeline],
) -> None:
    _, pipeline = ran

    result, known = status.expand_current(pipeline)

    assert result == expansion.Expansion(
        expanded={"p/_stage_cut": _CUTS, "p/_stage_build": _BUILDS},
        listed={"p/_stage_cut": _CUTS, "p/_stage_build": _BUILDS},
        not_expanded={},
        listings={},
        refused=set[str](),
        waits_on={},
    )
    assert sorted(pipeline.list_stages()) == sorted(["p/_stage_plan", *_CUTS, *_BUILDS])
    assert list(known.explanations) == ["p/_stage_plan"], "the walk's decisions, for reuse"


def test_a_template_reached_through_another_pipeline_expands_after_the_one_it_is_mapped_over(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_composed``: report lists p/_stage_build, which its walk reaches first, before
    p/_stage_cut, which it is mapped over. With p/_stage_plan current every template expands,
    each after the one it is mapped over; pivot 0.10.4, taking the templates in the order the
    pipeline lists them, left p/_stage_build and report/_stage_final not expanded."""
    root = set_project_root
    monkeypatch.chdir(root)
    _write_plan(root, {"a": 1, "b": 2})
    executor.run(pipeline=_composed(root))
    pipeline = _composed(root)

    result, _ = status.expand_current(pipeline)

    assert result["not_expanded"] == {}
    assert result["expanded"] == {
        "p/_stage_cut": _CUTS,
        "p/_stage_build": _BUILDS,
        "report/_stage_final": _FINALS,
    }
    assert sorted(pipeline.list_stages()) == sorted(["p/_stage_plan", *_CUTS, *_BUILDS, *_FINALS])
    templates = pipeline.list_templates()
    assert templates.index("p/_stage_build") < templates.index("p/_stage_cut")


@pytest.mark.parametrize(
    ("build", "templates"),
    [
        pytest.param(
            _reentered,
            ["alpha/_stage_cut", "alpha/_stage_report", "beta/_stage_build", "beta/_stage_final"],
            id="re_entered",
        ),
        pytest.param(
            _nested,
            ["alpha/_stage_cut", "alpha/_stage_final", "alpha/_stage_twin", "beta/_stage_build"],
            id="nested",
        ),
    ],
)
def test_a_pipeline_expands_a_mapped_stage_it_lists_before_the_one_it_is_mapped_over(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    build: Callable[[pathlib.Path], compose.Pipeline],
    templates: list[str],
) -> None:
    """``_reentered`` and ``_nested``: alpha's mapped stages are ``templates``, and it lists
    beta/_stage_build before alpha/_stage_cut, which it is mapped over. With alpha/_stage_plan
    current every mapped stage expands, each after the one it is mapped over, as the run expands
    them, and the result holds them in the order alpha lists them; pivot 0.10.4 took them in
    that order and left each of beta's stages, and every stage mapped over their instances, not
    expanded."""
    root = set_project_root
    monkeypatch.chdir(root)
    _write_plan(root, {"a": 1, "b": 2})
    executor.run(pipeline=build(root))
    pipeline = build(root)

    result, _ = status.expand_current(pipeline)

    listed = pipeline.list_templates()
    assert sorted(listed) == templates
    assert listed.index("beta/_stage_build") < listed.index("alpha/_stage_cut")
    assert result["not_expanded"] == {}
    assert list(result["expanded"].items()) == [(name, _every_instance([name])) for name in listed]
    assert sorted(pipeline.list_stages()) == sorted(
        ["alpha/_stage_plan", *_every_instance(templates)]
    )


def _run_in_new_project(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    build: Callable[[pathlib.Path], compose.Pipeline],
) -> tuple[compose.Pipeline, dict[str, StageStatus]]:
    """``build(root)`` in a new project at ``root``, and the status of each stage of its run."""
    for marker in (".pivot", ".git"):
        (root / marker).mkdir(parents=True)
    monkeypatch.setattr(project, "_project_root_cache", root)
    config_io.clear_config_cache()
    monkeypatch.chdir(root)
    _write_plan(root, {"a": 1, "b": 2})
    pipeline = build(root)
    results = executor.run(pipeline=pipeline)
    return pipeline, {name: StageStatus(result["status"]) for name, result in results.items()}


def _stages_dir_files(root: pathlib.Path) -> dict[str, bytes]:
    """Each file in the stages directory of the project at ``root`` (locks, listings), by its
    path there."""
    stages_dir = root / ".pivot" / "stages"
    return {
        path.relative_to(stages_dir).as_posix(): path.read_bytes()
        for path in sorted(stages_dir.rglob("*"))
        if path.is_file()
    }


def test_the_registration_order_moves_no_stage_name_fingerprint_or_lock_byte(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_composed``, each run in a project of its own, its stages of p registered in the order
    ``Pipeline._upstream_closure`` gives them and in the reverse of that order: both runs run
    every stage and instance, of the same names, with the same fingerprints, and leave the same
    locks and listings, byte for byte. So the order a pipeline registers the stages of other
    pipelines in keys no stage name, fingerprint or lock."""
    walk = compose.Pipeline._upstream_closure

    def reversed_walk(
        pipeline: compose.Pipeline,
    ) -> list[tuple[compose.Pipeline, compose._StageNode]]:
        return walk(pipeline)[::-1]

    def composed_backward(root: pathlib.Path) -> compose.Pipeline:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(compose.Pipeline, "_upstream_closure", reversed_walk)
            return _composed(root)

    walked, walked_ran = _run_in_new_project(tmp_path / "walked", monkeypatch, _composed)
    backward, backward_ran = _run_in_new_project(
        tmp_path / "backward", monkeypatch, composed_backward
    )

    assert backward.list_templates() != walked.list_templates(), "p's stages in another order"
    every = ["p/_stage_plan", *_CUTS, *_BUILDS, *_FINALS]
    assert backward_ran == walked_ran == dict.fromkeys(every, StageStatus.RAN)
    assert sorted(backward.list_stages()) == sorted(walked.list_stages()) == sorted(every)
    assert {name: backward.ensure_fingerprint(name) for name in every} == {
        name: walked.ensure_fingerprint(name) for name in every
    }
    backward_files = _stages_dir_files(tmp_path / "backward")
    assert sorted(path for path in backward_files if path.endswith(".lock")) == sorted(
        f"{name}.lock" for name in every
    )
    assert backward_files == _stages_dir_files(tmp_path / "walked")


def test_expanding_again_replaces_the_last_expansion(
    ran: tuple[pathlib.Path, compose.Pipeline],
) -> None:
    root, pipeline = ran
    status.expand_current(pipeline)
    _write_plan(root, {"a": 1, "b": 2, "c": 3})

    result, _ = status.expand_current(pipeline)

    assert result["expanded"] == {}, "the producer is stale now"
    assert pipeline.list_stages() == ["p/_stage_plan"]


def test_a_stale_producer_leaves_its_templates_not_expanded_naming_why(
    ran: tuple[pathlib.Path, compose.Pipeline],
) -> None:
    root, pipeline = ran
    _write_plan(root, {"a": 1, "b": 3})

    result, _ = status.expand_current(pipeline)
    rows = status.not_expanded_status(result)

    assert result["expanded"] == {}
    assert result["not_expanded"]["p/_stage_cut"].startswith("waits for 'p/_stage_plan': ")
    assert result["refused"] == set[str](), "a template waiting for its producer is not refused"
    assert [(row["name"], row["status"]) for row in rows] == [
        ("p/_stage_cut", "not_expanded"),
        ("p/_stage_build", "not_expanded"),
    ]
    assert rows[0]["reason"].startswith(status.NOT_EXPANDED_REASON_PREFIX)


def test_keys_come_from_the_recorded_listing_not_the_workspace(
    ran: tuple[pathlib.Path, compose.Pipeline],
) -> None:
    """The producer's directory is gone from the workspace but its outputs are in the cache, so
    it is current, and its keys come from the listing its lock records."""
    root, pipeline = ran
    plan_dir = root / "data" / "p" / "_stage_plan"
    for name in os.listdir(plan_dir):
        os.unlink(plan_dir / name)
    os.rmdir(plan_dir)

    result, _ = status.expand_current(pipeline)

    assert result["expanded"]["p/_stage_cut"] == _CUTS


def test_outputs_missing_from_the_cache_count_as_current_only_when_pullable_with_a_remote(
    ran: tuple[pathlib.Path, compose.Pipeline], monkeypatch: pytest.MonkeyPatch
) -> None:
    """p/_stage_plan's outputs left the cache and the workspace, so the skip decision runs it.
    An expansion that names an outcome leaves p/_stage_cut waiting for it, with a remote too: a
    run never pulls. ``pullable`` counts it current once a remote, which a pull restores it
    from, is configured."""
    root, pipeline = ran
    _empty_cache(root)
    plan_dir = root / "data" / "p" / "_stage_plan"
    for name in os.listdir(plan_dir):
        os.unlink(plan_dir / name)

    without_remote, _ = status.expand_current(pipeline)
    pullable_without_remote, _ = status.expand_current(pipeline, pullable=True)
    monkeypatch.setattr(remote_config, "list_remotes", lambda: {"origin": "s3://bucket/cache"})
    with_remote, _ = status.expand_current(pipeline)
    pullable_with_remote, _ = status.expand_current(pipeline, pullable=True)

    for waiting in (without_remote, pullable_without_remote, with_remote):
        assert waiting["expanded"] == {}
        reason = waiting["not_expanded"]["p/_stage_cut"]
        assert reason.startswith("waits for 'p/_stage_plan': "), reason
        assert "Outputs missing from cache" in reason, reason
    assert pullable_with_remote["expanded"]["p/_stage_cut"] == _CUTS, "restorable from the remote"


def _remove_plan_listing(root: pathlib.Path) -> None:
    for listing in (root / ".pivot" / "stages" / "p").glob("_stage_plan=*.listing"):
        listing.unlink()


def _plan_record(pipeline: compose.Pipeline) -> DirHash:
    """The record p/_stage_plan's lock keeps for its directory output."""
    producer = pipeline.get_stage("p/_stage_plan")
    record = expansion.recorded_directory(
        producer["outs"][0].identity,
        expansion.stage_lock(producer, config.locate_state_dir()).read(
            view=workspace.DISK, foresee=None
        ),
    )
    assert record is not None
    return record


def _corrupt_plan_listing(root: pathlib.Path) -> None:
    for listing in (root / ".pivot" / "stages" / "p").glob("_stage_plan=*.listing"):
        listing.write_bytes(listing.read_bytes() + b"junk\n")


def _keep_plan_listing(_root: pathlib.Path) -> None:
    pass


@pytest.mark.parametrize(
    ("plan", "change", "listed"),
    [
        pytest.param({"a": 1, "b": 2}, _remove_plan_listing, {"p/_stage_cut"}),
        pytest.param({"a": 1, "b": 2}, _corrupt_plan_listing, set[str]()),
        pytest.param({"a b": 1}, _keep_plan_listing, set[str]()),
    ],
    ids=["listing_removed", "listing_corrupt", "key_names_no_stage"],
)
def test_a_producer_only_a_pull_brings_up_to_date_reads_no_listing_unless_pullable(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: dict[str, int],
    change: Callable[[pathlib.Path], None],
    listed: set[str],
) -> None:
    """p/_stage_plan ran over ``plan``; then its outputs left the cache and the workspace, and a
    remote is configured, so only a pull would bring it up to date. An expansion that names an
    outcome leaves p/_stage_cut waiting for it whatever its listing holds: it reads no listing
    and refuses nothing. ``pullable`` expands from that listing, so a listing ``change`` leaves
    removed (``listings`` names it, for a pull to fetch) or corrupt, or a key that cannot name a
    stage, refuses p/_stage_cut."""
    root = set_project_root
    monkeypatch.chdir(root)
    _write_plan(root, plan)
    executor.run(pipeline=_pipeline(root))
    pipeline = _pipeline(root)
    monkeypatch.setattr(remote_config, "list_remotes", lambda: {"origin": "s3://bucket/cache"})
    record = _plan_record(pipeline)
    _empty_cache(root)
    plan_dir = root / "data" / "p" / "_stage_plan"
    for name in os.listdir(plan_dir):
        os.unlink(plan_dir / name)
    change(root)

    waiting, _ = status.expand_current(pipeline)
    pullable, _ = status.expand_current(pipeline, pullable=True)

    for result in (waiting, pullable):
        assert result["expanded"] == {}
        assert list(result["not_expanded"]) == ["p/_stage_cut", "p/_stage_build"]
    assert waiting["not_expanded"]["p/_stage_cut"].startswith("waits for 'p/_stage_plan': ")
    assert (waiting["refused"], waiting["listings"]) == (set[str](), {})
    assert pullable["refused"] == {"p/_stage_cut"}
    assert pullable["listings"] == dict.fromkeys(
        listed, expansion.MissingListing(record, "its lock or .pvt records")
    )


def test_a_listing_neither_committed_nor_cached_is_named_for_pull_to_fetch(
    ran: tuple[pathlib.Path, compose.Pipeline], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, pipeline = ran
    monkeypatch.setattr(remote_config, "list_remotes", lambda: {"origin": "s3://bucket/cache"})
    record = _plan_record(pipeline)
    _empty_cache(root)
    _remove_plan_listing(root)

    result, _ = status.expand_current(pipeline)

    assert "the listing of 'p/_stage_plan' is missing" in result["not_expanded"]["p/_stage_cut"]
    assert result["listings"] == {
        "p/_stage_cut": expansion.MissingListing(record, "its lock or .pvt records")
    }
    assert result["not_expanded"]["p/_stage_build"] == (
        "mapped over the instances of 'p/_stage_cut', which is not expanded"
    )
    assert result["refused"] == {"p/_stage_cut"}, (
        "the template over the missing listing is refused, its chain only waits"
    )


def test_every_template_over_a_missing_listing_names_it_for_pull_to_fetch(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two templates mapped over one producer's files both name its missing listing, the one
    that reads it and the one that reuses that read, so a pull of either fetches it."""
    root = set_project_root
    monkeypatch.chdir(root)
    _write_plan(root, {"a": 1, "b": 2})

    def twin_pipeline() -> compose.Pipeline:
        with compose.Pipeline("p", root=root) as pipeline:
            plan = compose.stage(_stage_plan)(pipeline.input("plan.yaml", t=dict[str, int]))
            compose.stage(_stage_cut)(pipeline.map(plan), params=_CutParams())
            compose.stage(_stage_twin)(pipeline.map(plan))
        return pipeline

    executor.run(pipeline=twin_pipeline())
    pipeline = twin_pipeline()
    monkeypatch.setattr(remote_config, "list_remotes", lambda: {"origin": "s3://bucket/cache"})
    record = _plan_record(pipeline)
    _empty_cache(root)
    _remove_plan_listing(root)

    result, _ = status.expand_current(pipeline)

    missing = expansion.MissingListing(record, "its lock or .pvt records")
    assert result["listings"] == {"p/_stage_cut": missing, "p/_stage_twin": missing}


def test_a_missing_listing_names_the_run_that_writes_it_again(
    ran: tuple[pathlib.Path, compose.Pipeline],
) -> None:
    """A producer whose listing neither its stage directory nor the cache holds leaves its
    templates unexpanded, in a command and in a run, saying `pivot repro --force` fixes it."""
    root, pipeline = ran
    record = _plan_record(pipeline)
    cached = cache.resolve_cache_object_path(
        config.locate_cache_dir() / "files", record["hash"], notice=False
    )
    assert cached is not None
    cached.unlink()
    _remove_plan_listing(root)

    result, _ = status.expand_current(pipeline)
    run = executor.run(pipeline=_pipeline(root))

    remedy = "`pivot repro --force p/_stage_plan` writes it again"
    assert remedy in result["not_expanded"]["p/_stage_cut"], result["not_expanded"]
    assert remedy in run["p/_stage_cut"]["reason"], run["p/_stage_cut"]
    assert run["p/_stage_cut"]["reason"] == result["not_expanded"]["p/_stage_cut"]
    assert result["refused"] == {"p/_stage_cut"}


def test_a_refused_key_reads_the_same_in_a_command_and_in_a_run(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = set_project_root
    monkeypatch.chdir(root)
    _write_plan(root, {"a b": 1})
    run = executor.run(pipeline=_pipeline(root))
    pipeline = _pipeline(root)

    result, _ = status.expand_current(pipeline)

    reason = run["p/_stage_cut"]["reason"]
    assert reason.startswith("cannot expand over the files of 'p/_stage_plan': file 'a b.yaml'")
    assert result["not_expanded"]["p/_stage_cut"] == reason
    assert result["refused"] == {"p/_stage_cut"}


def test_a_refused_expansion_leaves_its_template_and_its_chain_not_expanded(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Instance `p/_stage_fields@b`'s field `_stage_y` and pipeline `p/_stage_fields@b`'s stage
    `_stage_y` would both write `data/p/_stage_fields@b/_stage_y.yaml`."""
    root = set_project_root
    monkeypatch.chdir(root)
    _write_plan(root, {"a": 1, "b": 2})
    with compose.Pipeline("p", root=root) as mapped:
        plan = compose.stage(_stage_plan)(mapped.input("plan.yaml", t=dict[str, int]))
        fields = compose.stage(_stage_fields)(mapped.map(plan))
        compose.stage(_stage_build)(fields["_stage_y"])
    with compose.Pipeline("p/_stage_fields@b", root=root) as static:
        compose.stage(_stage_y)()
    pipeline = compose.Pipeline("all", root=root)
    pipeline.include(mapped)
    pipeline.include(static)
    executor.run(pipeline=pipeline, stages=["p/_stage_plan"])

    result, _ = status.expand_current(pipeline)

    assert "both write" in result["not_expanded"]["p/_stage_fields"]
    assert "p/_stage_build" in result["not_expanded"]
    assert result["refused"] == {"p/_stage_fields"}
    assert sorted(pipeline.list_stages()) == ["p/_stage_fields@b/_stage_y", "p/_stage_plan"]


def test_a_pipeline_without_templates_reads_nothing(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = set_project_root
    with compose.Pipeline("p", root=root) as pipeline:
        compose.stage(_stage_build)(pipeline.input("cut.yaml", t=dict[str, int]))

    def _no_walk(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("no stage is walked")

    monkeypatch.setattr(status, "walk_run_cache", _no_walk)

    expanded, walked = status.expand_current(pipeline)
    assert expanded == expansion.Expansion(
        expanded={}, listed={}, not_expanded={}, listings={}, refused=set[str](), waits_on={}
    )
    # The view is a live record with no equality of its own: compare every other field
    assert {name: value for name, value in walked._asdict().items() if name != "workspace"} == {
        name: value for name, value in status.no_walk()._asdict().items() if name != "workspace"
    }
    assert (walked.workspace.skipped(root), walked.workspace.bits()) == (None, frozenset())


def test_a_producer_counts_as_current_through_pull_only_by_its_recovery() -> None:
    """Under ``pullable``, with a remote configured, a producer is current when pull brings it
    up to date: its explanation carries a recovery, and so does each stale stage above it. A
    stage whose cacheable output is missing beside an edited metric reads the cache reason but
    has no recovery, so neither it nor a stage below it counts."""
    rows = [
        ("p/plan", Recovery.PULL_OUTPUTS, list[str]()),
        ("p/edited", None, list[str]()),
        ("p/below_plan", Recovery.UPSTREAM, ["p/plan"]),
        ("p/below_edited", Recovery.UPSTREAM, ["p/edited"]),
        ("p/reads", Recovery.PULL_READS, list[str]()),
    ]

    assert status.pullable_stages(rows) == {"p/plan", "p/below_plan", "p/reads"}


_INSTANCE_LOCK = LockData(
    code_manifest={}, params={}, dep_hashes={}, output_hashes={}, instance_of="p/pack"
)
_FIELDLESS_LOCK = LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={})


@pytest.mark.parametrize(
    ("lock_data", "records", "expected"),
    [
        pytest.param(_INSTANCE_LOCK, [], "p/pack", id="lock-alone"),
        pytest.param(None, [NoCommitRecord(instance_of="p/pack")], "p/pack", id="record-alone"),
        pytest.param(
            _INSTANCE_LOCK, [NoCommitRecord(instance_of="p/pack")], "p/pack", id="all-agree"
        ),
        pytest.param(_INSTANCE_LOCK, [NoCommitRecord()], None, id="record-names-none"),
        pytest.param(
            _FIELDLESS_LOCK, [NoCommitRecord(instance_of="p/pack")], None, id="lock-names-none"
        ),
        pytest.param(
            _INSTANCE_LOCK,
            [NoCommitRecord(instance_of="p/pack"), NoCommitRecord()],
            None,
            id="one-of-two-records-names-none",
        ),
        pytest.param(
            _INSTANCE_LOCK,
            [NoCommitRecord(instance_of="p/pack"), NoCommitRecord(instance_of="p/other")],
            None,
            id="records-name-different-stages",
        ),
        pytest.param(None, [], None, id="nothing-recorded"),
    ],
)
def test_an_instance_needs_every_recorded_membership_to_agree(
    lock_data: LockData | None, records: list[NoCommitRecord], expected: str | None
) -> None:
    """Neither the lock nor a `nocommit:` record decides alone: a record can be older than the
    lock (a committed skip rewrites the lock) or newer (a later `--no-commit` run)."""
    assert expansion.recorded_instance_of(lock_data, iter(records)) == expected


@pytest.mark.parametrize(
    "records",
    [
        pytest.param([], id="no-record"),
        pytest.param([NoCommitRecord(instance_of="p/pack")], id="record-names-the-stage"),
    ],
)
def test_a_lock_in_the_other_stages_directory_proves_no_membership(
    records: list[NoCommitRecord],
) -> None:
    """While a `core.state_dir` move leaves the lock in the project's other stages directory,
    no skip rewrites it, so it still names what the runs before the move left."""
    assert (
        expansion.recorded_instance_of(_INSTANCE_LOCK, iter(records), lock_elsewhere=True) is None
    )
