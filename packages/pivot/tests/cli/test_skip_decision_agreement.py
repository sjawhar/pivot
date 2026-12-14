from __future__ import annotations

import contextlib
import http.server
import json
import os
import pathlib
import re
import shutil
import tempfile
import threading
import urllib.parse
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple, cast, override

import anyio
import boto3
import pydantic
import pytest
import yaml

import pivot
from pivot import api, compose, discovery, parameters, run_history, skip, stage_def, types
from pivot.engine import agent_rpc, engine
from pivot.remote import keys
from pivot.storage import cache, lock, state
from tests import helpers
from tests.cli import test_cli_params as params_tests
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_remote_run_cache as restores

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Callable, Iterator, Sequence


class Seen(NamedTuple):
    outcome: str
    run_key: str | None
    waits_on: list[str]


class _Ran(dict[str, Seen]):
    stderr: str
    events: list[dict[str, Any]]

    def __init__(
        self,
        rows: dict[str, Seen],
        proc: subprocess.CompletedProcess[str],
        events: list[dict[str, Any]],
    ) -> None:
        super().__init__(rows)
        self.stderr = proc.stderr
        self.events = events


class _Predicted(dict[str, dict[str, Seen]]):
    root: pathlib.Path
    commands: dict[str, subprocess.CompletedProcess[str]]
    api_rows: list[dict[str, Any]]
    rows: dict[str, dict[str, dict[str, Any]]]
    before_run: pathlib.Path | None

    def __init__(self, root: pathlib.Path) -> None:
        super().__init__()
        self.root = root
        self.commands = {}
        self.api_rows = []
        self.rows = {}
        self.before_run = None


class _Params(stage_def.StageParams):
    value: str = "a"


class _DeepParams(stage_def.StageParams):
    data: Any = None


def _helper_value(params: _Params) -> str:
    return params.value


def _helper_deep(params: _DeepParams) -> str:
    return str(params.data)


def _helper_read(raw: str) -> str:
    return raw.upper()


def _helper_tail(raw: str) -> str:
    return raw + "!"


def _helper_last(raw: str) -> str:
    return raw + "?"


def _helper_unsafe(params: _Params) -> str:
    return params.value + _UNSAFE[0]


_UNSAFE = ["!"]


def _helper_metric(params: _Params) -> Annotated[str, compose.metric]:
    return params.value


def _helper_grow(raw: str, previous: str) -> Annotated[str, compose.incremental]:
    return previous + raw


def _helper_plan(params: _Params) -> Annotated[dict[str, str], compose.directory]:
    return {f"{name}.txt": name for name in params.value.split()}


def _helper_hash_read(pin: str) -> str:
    return pivot.read_by_hash(pin.strip()).read_text()


# Past pydantic's serialization depth: the decision refuses the params
_TOO_DEEP_TO_SERIALIZE = 255
# The deepest param the decision encodes
_DEEPEST = _TOO_DEEP_TO_SERIALIZE - 1
# Past the C JSON encoder's depth: the lock comparison cannot encode a locked value this deep
_TOO_DEEP_TO_COMPARE = 10_005
_DEEP_PARAMS_CODE = """\
class _DeepParams(stage_def.StageParams):
    data: Any = None


def _nested(depth, leaf="private-leaf"):
    value = leaf
    for _ in range(depth):
        value = [value]
    return value
"""


def _home(root: pathlib.Path) -> pathlib.Path:
    home = root.parent / "home"
    home.mkdir(exist_ok=True)
    return home


def _cli(root: pathlib.Path, *args: str) -> subprocess.CompletedProcess[str]:
    return helpers.run_pivot(root, _home(root), *args)


def _seed(root: pathlib.Path, *args: str) -> None:
    helpers.ok(_cli(root, "repro", *args))


def _project(tmp_path: pathlib.Path, pipeline: str = "value") -> pathlib.Path:
    root, _ = helpers.git_project(tmp_path)
    params = 'class _Params(stage_def.StageParams):\n    value: str = "a"\n'
    if pipeline == "chain":
        helpers.create_pipeline_py(
            [_helper_value, _helper_read, _helper_tail],
            path=root,
            names={"_helper_value": "a", "_helper_read": "b", "_helper_tail": "c"},
            extra_code=params,
            args={"b": {"raw": "a_out"}, "c": {"raw": "b_out"}},
        )
    elif pipeline == "input":
        helpers.create_pipeline_py(
            [_helper_read],
            path=root,
            names={"_helper_read": "read"},
            args={
                "read": {"raw": "pipeline.input('data/raw/input.txt', path='data/raw/input.txt')"}
            },
        )
        (root / "data/raw").mkdir(parents=True, exist_ok=True)
        (root / "data/raw/input.txt").write_text("a")
    elif pipeline == "metric":
        helpers.create_pipeline_py(
            [_helper_metric],
            path=root,
            names={"_helper_metric": "value"},
            extra_code=params,
        )
    elif pipeline == "incremental":
        helpers.create_pipeline_py(
            [_helper_grow],
            path=root,
            names={"_helper_grow": "grow"},
            args={
                "grow": {"raw": "pipeline.input('input.txt')", "previous": "pipeline.previous()"}
            },
        )
        (root / "data/raw").mkdir(parents=True, exist_ok=True)
        (root / "data/raw/input.txt").write_text("a")
    elif pipeline == "mapped":
        helpers.create_pipeline_py(
            [_helper_plan, _helper_read],
            path=root,
            names={"_helper_plan": "plan", "_helper_read": "read"},
            extra_code=params,
            args={"read": {"raw": "pipeline.map(plan_out)"}},
        )
        _params(root, {"test/plan": {"value": "a b"}})
    elif pipeline == "hash":
        helpers.create_pipeline_py(
            [_helper_hash_read],
            path=root,
            extra_imports="import pivot",
            names={"_helper_hash_read": "read"},
            args={"read": {"pin": "pipeline.input('pin.txt')"}},
        )
        (root / "data/raw").mkdir(parents=True, exist_ok=True)
    elif pipeline == "unsafe":
        helpers.create_pipeline_py(
            [_helper_unsafe],
            path=root,
            names={"_helper_unsafe": "value"},
            extra_code=params + '\n_UNSAFE = ["!"]\n',
        )
        helpers.ok(_cli(root, "config", "set", "core.unsafe_fingerprinting", "true"))
    elif pipeline in ("deep", "deepest"):
        value = (
            f"_nested({_TOO_DEEP_TO_SERIALIZE})"
            if pipeline == "deep"
            else f"_nested({_DEEPEST}, 'a')"
        )
        helpers.create_pipeline_py(
            [_helper_deep],
            path=root,
            extra_imports="from typing import Any",
            names={"_helper_deep": "value"},
            extra_code=_DEEP_PARAMS_CODE,
            args={"value": {"params": f"_DeepParams(data={value})"}},
        )
    else:
        assert pipeline == "value"
        helpers.create_pipeline_py(
            [_helper_value],
            path=root,
            names={"_helper_value": "value"},
            extra_code=params,
        )
    return root


def _params(root: pathlib.Path, values: dict[str, dict[str, object]]) -> None:
    (root / "params.yaml").write_text(yaml.safe_dump(values))


def _waits(reason: str) -> list[str]:
    ordinary = re.fullmatch(r"Upstream stale \(([^)]+)\)", reason)
    if ordinary is not None:
        return ordinary[1].split(", ")
    mapped = re.match(r"Not yet expanded: waits for '([^']+)'", reason)
    return [mapped[1]] if mapped is not None else []


def _seen(row: dict[str, Any], waits_on: list[str] | None = None) -> Seen:
    return Seen(
        row["outcome"], row["run_key"], _waits(row["reason"]) if waits_on is None else waits_on
    )


@contextlib.contextmanager
def _loaded(root: pathlib.Path) -> Iterator[api.PipelineLike]:
    with pytest.MonkeyPatch.context() as patch, api.project_scope(root):
        patch.chdir(root)
        patch.syspath_prepend(str(root))
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None
        yield pipeline


def _api_rows(
    root: pathlib.Path,
    targets: Sequence[str] = (),
    *,
    run_mode: bool = False,
    force: bool = False,
) -> list[dict[str, Any]]:
    with _loaded(root) as pipeline:
        decide = cast("Callable[..., list[dict[str, Any]]]", api.stage_decisions)
        return decide(pipeline, list(targets) or None, single_stage=run_mode, force=force)


async def _rpc_rows(pipeline: api.PipelineLike, stages: list[str]) -> dict[str, dict[str, Any]]:
    async with engine.Engine(pipeline=pipeline) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        rows = dict[str, dict[str, Any]]()
        for stage in stages:
            rows[stage] = cast(
                "dict[str, Any]",
                cast("object", await handler.handle_query("explain", {"stage": stage})),
            )
        return rows


def _text_rows(text: str) -> dict[str, Seen]:
    labels = {
        "SKIP": "skip",
        "RESTORE": "restore",
        "RESTORE (local run cache)": "run_cache",
        "RESTORE (remote run cache)": "run_cache",
        "WILL RUN": "run",
        "WILL RUN (forced)": "run",
        "WILL FAIL": "cannot_run",
        "WAITS": "waits",
        "NOT YET EXPANDED": "waits",
    }
    rows = dict[str, Seen]()
    for block in re.split(r"(?:^|\n)Stage: ", text)[1:]:
        name, _, body = block.partition("\n")
        status = re.search(r"^  Status: (.+)$", body, re.MULTILINE)
        assert status is not None, block
        # An orphaned instance carries no decision, as on `status --json`
        if status[1] == "ORPHANED (WILL BE REMOVED)":
            continue
        key = re.search(r"^  Run key: ([0-9a-f]{64})$", body, re.MULTILINE)
        reason = re.search(r"^  Reason: (.+)$", body, re.MULTILINE)
        rows[name] = Seen(
            labels[status[1]], key[1] if key else None, _waits(reason[1]) if reason else []
        )
    return rows


def _assert_unshown(proc: subprocess.CompletedProcess[str], refusal: str) -> None:
    """An ``--explain`` surface that refuses to show a param change too deep to show exits 1
    with nothing on stdout and one error, which starts with ``refusal``: the stage and the key."""
    assert (proc.returncode, proc.stdout) == (1, ""), proc.stderr
    errors = [line for line in proc.stderr.splitlines() if line.startswith("Error: ")]
    assert len(errors) == 1, proc.stderr
    assert errors[0].startswith(f"Error: {refusal}"), proc.stderr


def _prediction(
    root: pathlib.Path,
    *,
    targets: Sequence[str] = (),
    run_mode: bool = False,
    extra: tuple[str, ...] = (),
    unshown: str | None = None,
) -> dict[str, dict[str, Seen]]:
    """Every surface's prediction. With ``unshown``, each ``--explain`` surface must refuse to
    show a change (``_assert_unshown``) and gives no prediction."""
    predicted = _Predicted(root)
    allow_missing = "--allow-missing" in extra
    force = "--force" in extra
    rpc = dict[str, dict[str, Any]]()
    if not allow_missing:
        with _loaded(root) as pipeline:
            decide = cast("Callable[..., list[dict[str, Any]]]", api.stage_decisions)
            predicted.api_rows = decide(
                pipeline, list(targets) or None, single_stage=run_mode, force=force
            )
            predicted["api"] = {
                row["stage"]: _seen(row, row["waits_on"]) for row in predicted.api_rows
            }
            if not run_mode and not force:
                rpc = anyio.run(_rpc_rows, pipeline, list(predicted["api"]))
    if not run_mode and not force and not allow_missing:
        for surface, options in (("status", ()), ("status_explain", ("--explain",))):
            proc = _cli(root, "status", *targets, *options, "--json")
            predicted.commands[surface] = proc
            if options and unshown is not None:
                _assert_unshown(proc, unshown)
                continue
            helpers.ok(proc)
            rows = {
                row["name"]: row
                for row in json.loads(proc.stdout)["stages"]
                if row["status"] != "orphaned"
            }
            predicted.rows[surface] = rows
            predicted[surface] = {
                name: _seen(row, row["upstream_stale"] if row["status"] != "not_expanded" else None)
                for name, row in rows.items()
            }
        predicted.rows["rpc"] = rpc
        predicted["rpc"] = {name: _seen(row, row["waits_on"]) for name, row in rpc.items()}
    # Every stage cannot run: the only predictions a command may refuse before rendering
    all_cannot_run = "api" in predicted and {
        seen.outcome for seen in predicted["api"].values()
    } == {"cannot_run"}
    command = "run" if run_mode else "repro"
    for surface, options in (
        ("explain_text", ("--explain",)),
        ("dry_run", ("--dry-run", "--json")),
    ):
        proc = _cli(root, command, *targets, *options, *extra)
        predicted.commands[surface] = proc
        if options == ("--explain",) and unshown is not None:
            _assert_unshown(proc, unshown)
            continue
        # Missing dependencies and restart proofs are refused before dry-run rendering.
        if proc.returncode != 0:
            assert predicted["api"]
            assert {row.outcome for row in predicted["api"].values()} == {"cannot_run"}
            continue
        if surface == "explain_text":
            predicted[surface] = _text_rows(proc.stderr)
        else:
            rows = json.loads(proc.stdout)["stages"]
            predicted.rows[surface] = rows
            predicted[surface] = {name: _seen(row) for name, row in rows.items()}
    if not run_mode and not allow_missing:
        proc = _cli(root, "repro", "--all", "--keep-going", "--dry-run", "--json", *extra)
        predicted.commands["leave_out"] = proc
        # A run that leaves out every stage refuses (`MultipleDependencyError`), as one whose one
        # stage has a missing input does; `_assert_refused` checks its words
        if proc.returncode == 0 or not all_cannot_run:
            helpers.ok(proc)
            all_rows = json.loads(proc.stdout)["stages"]
            refused = {name: row for name, row in all_rows.items() if "outcome" not in row}
            for name, row in refused.items():
                assert predicted["api"][name].outcome == "cannot_run"
                assert row["would_run"] is False
            rows = {name: row for name, row in all_rows.items() if "outcome" in row}
            predicted.rows["leave_out"] = rows
            if not refused:
                predicted["leave_out"] = {name: _seen(row) for name, row in rows.items()}
    reference = predicted["api"] if "api" in predicted else predicted["dry_run"]
    text = _cli(root, command, *targets, "--dry-run", *extra)
    predicted.commands["dry_run_text"] = text
    # The text dry run refuses where the JSON one does (a missing dependency, a restart proof),
    # which a prediction gets only when every stage cannot run
    assert text.returncode == predicted.commands["dry_run"].returncode, text.stderr
    if text.returncode != 0:
        assert all_cannot_run, text.stderr
        assert text.returncode == 1, text.stderr
    else:
        words = {
            "skip": "would skip",
            "restore": "would restore",
            "run_cache": "would restore",
            "run": "would run",
            "cannot_run": "would fail",
            "waits": "would wait",
        }
        shown = dict(
            re.findall(
                r"^  ([^:]+): (would skip|would restore|would run|would fail|would wait|would expand) \(",
                text.stdout,
                re.MULTILINE,
            )
        )
        for name, seen in reference.items():
            mapped = (
                "status" in predicted.rows
                and name in predicted.rows["status"]
                and predicted.rows["status"][name]["status"] == "not_expanded"
            )
            assert shown[name] == ("would expand" if mapped else words[seen.outcome])
    if any(seen.outcome == "waits" for seen in reference.values()):
        scratch = pathlib.Path(tempfile.mkdtemp(dir=root.parent))
        predicted.before_run = scratch / "project"
        shutil.copytree(root, predicted.before_run, symlinks=True)
    return predicted


def _run(
    root: pathlib.Path,
    *,
    targets: Sequence[str] = (),
    run_mode: bool = False,
    extra: tuple[str, ...] = (),
) -> dict[str, Seen]:
    proc = _cli(root, "run" if run_mode else "repro", *targets, "--json", *extra)
    events = helpers.jsonl_events(proc.stdout)
    assert proc.returncode == (
        1
        if any(
            event["type"] == "stage_complete" and event["status"] == "failed" for event in events
        )
        else 0
    ), proc.stderr
    return _Ran(
        {event["stage"]: _seen(event, []) for event in events if event["type"] == "stage_complete"},
        proc,
        events,
    )


def assert_agree(predicted: dict[str, dict[str, Seen]], ran: dict[str, Seen]) -> None:
    assert isinstance(predicted, _Predicted)
    reference = predicted["api"] if "api" in predicted else predicted["dry_run"]
    for surface, rows in predicted.items():
        assert set(rows) == set(reference), surface
        for name, seen in rows.items():
            if seen.outcome != "waits":
                assert seen == ran[name], (surface, name)
                continue
            assert seen == reference[name], (surface, name)
            assert seen.run_key is None
            assert seen.waits_on != []
    # Replay from the state before the full run, then decide only with known upstream bytes.
    for name, seen in reference.items():
        if seen.outcome != "waits":
            continue
        with tempfile.TemporaryDirectory(dir=predicted.root.parent) as scratch:
            copied = pathlib.Path(scratch) / "project"
            assert predicted.before_run is not None
            shutil.copytree(predicted.before_run, copied, symlinks=True)
            _seed(copied, *seen.waits_on)
            after = _api_rows(copied, [name])
            actual = _run(copied, targets=[name])
            selected = [
                row for row in after if row["stage"] == name or row["stage"].startswith(f"{name}@")
            ]
            assert {row["stage"] for row in selected} == {
                stage for stage in actual if stage == name or stage.startswith(f"{name}@")
            }
            assert selected != []
            for row in selected:
                assert _seen(row, row["waits_on"]) == actual[row["stage"]] == ran[row["stage"]]
    if predicted.before_run is not None:
        shutil.rmtree(predicted.before_run.parent)


def _compare_copy(predicted: dict[str, dict[str, Seen]]) -> None:
    assert isinstance(predicted, _Predicted)
    with tempfile.TemporaryDirectory(dir=predicted.root.parent) as scratch:
        copied = pathlib.Path(scratch) / "project"
        shutil.copytree(predicted.root, copied, symlinks=True)
        assert_agree(predicted, _run(copied))


def _outcome(predicted: dict[str, dict[str, Seen]], expected: dict[str, str]) -> None:
    for surface, rows in predicted.items():
        assert {name: seen.outcome for name, seen in rows.items()} == expected, surface


def _reason(predicted: dict[str, dict[str, Seen]], stage: str, reason: str) -> None:
    assert isinstance(predicted, _Predicted)
    for rows in predicted.rows.values():
        if stage in rows:
            assert rows[stage]["reason"] == reason
    for row in predicted.api_rows:
        if row["stage"] == stage:
            assert row["reason"] == reason


def _lost_output(root: pathlib.Path, stage: str = "test/value") -> None:
    output = root / f"data/{stage}.txt"
    output.unlink()
    (record,) = shared._lock_data(root, stage)["output_hashes"].values()
    cache.get_cache_path(root / ".pivot/cache/files", record["hash"]).unlink()


def _local_row_project(tmp_path: pathlib.Path, pipeline: str = "value") -> tuple[pathlib.Path, str]:
    root = _project(tmp_path, pipeline)
    _seed(root)
    stage = "test/plan" if pipeline == "mapped" else "test/value"
    key = helpers.lock_run_key(root, stage)
    _params(root, {stage: {"value": "c d" if pipeline == "mapped" else "b"}})
    _seed(root)
    _params(root, {stage: {"value": "a b" if pipeline == "mapped" else "a"}})
    return root, key


def _drop_local_rows(root: pathlib.Path) -> None:
    """Delete every local run-cache row, as the coordinator deletes one a run cannot reuse."""
    with state.StateDB(root / ".pivot") as db:
        for name, _ in db.list_run_cache_rows():
            stage, _, input_hash = name.rpartition(":")
            db.apply_deferred_writes(
                stage, types.DeferredWrites(run_cache_delete_input_hashes=[input_hash])
            )
        assert db.list_run_cache_rows() == []


def _deep_lock_param(root: pathlib.Path, stage: str, key: str, depth: int) -> None:
    """Record param ``key`` in ``stage``'s lock as a list nested ``depth`` deep, built through
    anchors so the YAML stays flat."""
    path = root / f".pivot/stages/{stage}.lock"
    document = yaml.safe_load(path.read_text())
    del document["params"]
    anchors = "_a0: &a0 [1]\n" + "".join(f"_a{i}: &a{i} [*a{i - 1}]\n" for i in range(1, depth))
    path.write_text(anchors + yaml.safe_dump(document) + f"params:\n  {key}: *a{depth - 1}\n")


def _deepest_leaf(root: pathlib.Path, leaf: str) -> None:
    """Set the ``deepest`` pipeline's param in params.yaml to the same nesting with ``leaf`` at
    its innermost level, written in flow style so no YAML dumper walks it."""
    nested = "[" * _DEEPEST + json.dumps(leaf) + "]" * _DEEPEST
    (root / "params.yaml").write_text(f"test/value:\n  data: {nested}\n")


def test_a_matching_lock_with_every_output_on_disk_is_skip(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path)
    _seed(root)
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "skip"})
    _reason(predicted, "test/value", "unchanged")
    assert_agree(predicted, _run(root))


def test_an_output_edited_by_hand_is_restore(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path)
    _seed(root)
    output = root / "data/test/value.txt"
    output.unlink()
    output.write_text("hand edited")
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "restore"})
    _reason(predicted, "test/value", "restore outputs from cache")
    assert_agree(predicted, _run(root))
    assert output.read_text() == "a"
    assert isinstance(predicted, _Predicted)
    assert re.findall(
        r"^  Status: (.+)$", predicted.commands["explain_text"].stderr, re.MULTILINE
    ) == ["RESTORE"]


def test_an_output_missing_from_disk_is_restore(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path)
    _seed(root)
    output = root / "data/test/value.txt"
    output.unlink()
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "restore"})
    _reason(predicted, "test/value", "restore outputs from cache")
    assert_agree(predicted, _run(root))
    assert output.read_text() == "a"


def test_an_output_on_neither_disk_nor_cache_is_run(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path)
    _seed(root)
    _lost_output(root)
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "run"})
    _reason(predicted, "test/value", "Outputs missing from cache")
    assert isinstance(predicted, _Predicted)
    assert predicted.rows["status"]["test/value"]["recovery"] == "pull_outputs"
    assert_agree(predicted, _run(root))


def test_dry_run_allow_missing_with_an_output_on_neither_disk_nor_cache_is_run(
    tmp_path: pathlib.Path,
) -> None:
    root = _project(tmp_path)
    _seed(root)
    _lost_output(root)
    predicted = _prediction(root, extra=("--allow-missing",))
    _outcome(predicted, {"test/value": "run"})
    assert_agree(predicted, _run(root))


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_a_changed_or_missing_metric_output_is_run(tmp_path: pathlib.Path, damage: str) -> None:
    root = _project(tmp_path, "metric")
    _seed(root)
    with _loaded(root) as pipeline:
        output = helpers.get_output_path("test/value", pipeline=pipeline)
    output.unlink()
    if damage == "changed":
        output.write_text("other")
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "run"})
    _reason(predicted, "test/value", f"Metric output {damage}: test/value")
    assert_agree(predicted, _run(root))


def test_params_a_b_a_is_run_cache_from_the_local_row(tmp_path: pathlib.Path) -> None:
    root, key = _local_row_project(tmp_path)
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "run_cache"})
    _reason(predicted, "test/value", "local run cache")
    assert isinstance(predicted, _Predicted)
    assert [(row["source"], row["run_key"]) for row in predicted.api_rows] == [("local", key)]
    for surface in ("status", "status_explain", "dry_run", "leave_out"):
        assert "source" not in predicted.rows[surface]["test/value"]
    assert_agree(predicted, _run(root))


@pytest.mark.parametrize(
    "remote_enabled", [False, True], ids=["local-only", "remote-also-holds-row"]
)
def test_params_a_b_a_with_an_output_the_cache_lacks_is_run(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    remote_enabled: bool,
) -> None:
    root = _project(tmp_path)
    if remote_enabled:
        remote = shared._remote_for(request, "s3")
        for name, value in remote.env.items():
            monkeypatch.setenv(name, value)
        helpers.ok(_cli(root, "config", "set", "remotes.origin", remote.url))
        helpers.ok(_cli(root, "config", "set", "remote.run_cache", "true"))
    _seed(root)
    if remote_enabled:
        helpers.ok(_cli(root, "push", "--remote-run-cache"))
    _params(root, {"test/value": {"value": "b"}})
    _seed(root)
    _params(root, {"test/value": {"value": "a"}})
    with state.StateDB(root / ".pivot", readonly=True) as db:
        rows = [json.loads(body) for _, body in db.list_run_cache_rows()]
    hashes = {output["hash"] for row in rows for output in row["output_hashes"]}
    for content_hash in hashes:
        cache.get_cache_path(root / ".pivot/cache/files", content_hash).unlink()
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "run"})
    assert_agree(predicted, _run(root))


@pytest.mark.parametrize(
    ("local_row", "outcome", "reason"),
    [
        pytest.param(True, "run_cache", "local run cache", id="local-row"),
        pytest.param(False, "run", "Params changed", id="no-row"),
    ],
)
def test_a_locked_param_too_deep_to_compare_is_changed(
    tmp_path: pathlib.Path, local_row: bool, outcome: str, reason: str
) -> None:
    """A locked param nested past the C JSON encoder's depth cannot equal the current params, so
    the lock does not match: the seed's local row at the current key restores the stage, and with
    no row the stage runs. Each ``--explain`` surface refuses to show the change, naming the
    stage and the key."""
    root = _project(tmp_path)
    _seed(root)
    key = helpers.lock_run_key(root, "test/value")
    if not local_row:
        _drop_local_rows(root)
    _deep_lock_param(root, "test/value", "value", _TOO_DEEP_TO_COMPARE)
    predicted = _prediction(
        root, unshown="Parameter 'value' of stage 'test/value' is nested too deep to "
    )
    _outcome(predicted, {"test/value": outcome})
    _reason(predicted, "test/value", reason)
    assert {rows["test/value"].run_key for rows in predicted.values()} == {key}
    assert_agree(predicted, _run(root))


def test_a_deepest_param_changed_only_at_its_innermost_level_runs_and_back_is_run_cache(
    tmp_path: pathlib.Path,
) -> None:
    """A param as deep as the decision encodes, changed only at its innermost value, gets another
    run key: every surface runs the stage, with no restore. Changed back (a, b, a), every
    surface restores it from the first run's local row, at the first run's key."""
    root = _project(tmp_path, "deepest")
    _seed(root)
    key = helpers.lock_run_key(root, "test/value")
    _deepest_leaf(root, "b")
    changed = _prediction(root)
    _outcome(changed, {"test/value": "run"})
    _reason(changed, "test/value", "Params changed")
    assert key not in {rows["test/value"].run_key for rows in changed.values()}
    assert_agree(changed, _run(root))
    _deepest_leaf(root, "a")
    back = _prediction(root)
    _outcome(back, {"test/value": "run_cache"})
    _reason(back, "test/value", "local run cache")
    assert {rows["test/value"].run_key for rows in back.values()} == {key}
    assert_agree(back, _run(root))


def _remote_project(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    *,
    asked: bool = True,
    length: int = 3,
) -> tuple[shared._Clones, shared._Bucket]:
    remote = shared._remote_for(request, "s3")
    for name, value in remote.env.items():
        monkeypatch.setenv(name, value)
    client = cast(
        "shared._S3Client",
        boto3.client(
            "s3",
            endpoint_url=remote.env["AWS_ENDPOINT_URL"],
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="x",
        ),
    )
    bucket = shared._Bucket(remote, client, urllib.parse.urlsplit(remote.url).netloc)
    source = tmp_path / "source"
    source.mkdir()
    stages = [_helper_read, _helper_tail, _helper_last][:length]
    path = helpers.create_pipeline_py(
        stages,
        path=source,
        names={"_helper_read": "first", "_helper_tail": "second", "_helper_last": "third"},
        args={
            "first": {"raw": "pipeline.input('in.txt')"},
            "second": {"raw": "first_out"},
            "third": {"raw": "second_out"},
        },
    )
    code = path.read_text().replace('Pipeline("test")', 'Pipeline("p")')
    made = shared._clones(tmp_path, remote, code, {"data/raw/in.txt": "hello\n"})
    shared._run_and_push(made, remote)
    if asked:
        helpers.ok(_cli(made.b, "config", "set", "remote.run_cache", "true"))
    return made, bucket


def test_a_remote_row_is_run_cache_from_the_remote(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    made, _ = _remote_project(tmp_path, request, monkeypatch)
    predicted = _prediction(made.b)
    _outcome(predicted, dict.fromkeys(shared._CHAIN, "run_cache"))
    assert isinstance(predicted, _Predicted)
    assert [row["source"] for row in predicted.api_rows] == ["remote"] * 3
    for surface in ("status", "status_explain", "dry_run", "leave_out"):
        for row in predicted.rows[surface].values():
            assert {"source", "outcome", "run_key"} <= set(row), (surface, row)
        assert [row["source"] for row in predicted.rows[surface].values()] == ["remote"] * 3
    assert_agree(predicted, _run(made.b))


def test_a_remote_row_without_the_remote_tier_is_run(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    made, _ = _remote_project(tmp_path, request, monkeypatch, asked=False)
    predicted = _prediction(made.b)
    _outcome(predicted, {"p/first": "run", "p/second": "waits", "p/third": "waits"})
    assert_agree(predicted, _run(made.b))


def test_a_remote_object_whose_bytes_fail_their_hash_is_the_one_difference(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made, bucket = _remote_project(tmp_path, request, monkeypatch)
    (content_hash,) = shared._output_hashes(made.a, "p/first")
    bucket.client.put_object(
        Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, content_hash), Body=b"corrupt"
    )
    predicted = _prediction(made.b)
    _outcome(predicted, dict.fromkeys(shared._CHAIN, "run_cache"))
    proc = _cli(made.b, "repro", "--json")
    helpers.ok(proc)
    events = helpers.completed_stages(proc.stdout)
    assert (events["p/first"]["outcome"], events["p/first"]["run_key"]) == (
        "run",
        helpers.lock_run_key(made.a, "p/first"),
    )
    warnings = [
        line
        for line in proc.stderr.splitlines()
        if line.startswith("Stage 'p/first': remote run cache miss")
    ]
    assert len(warnings) == 1
    assert re.findall(r"Hash mismatch: expected ([0-9a-f]{16})", warnings[0]) == [content_hash]
    for stage in shared._CHAIN[1:]:
        assert _seen(events[stage], []) == predicted["api"][stage]


class _FaultServer(http.server.ThreadingHTTPServer):
    fault: str

    def __init__(self, fault: str) -> None:
        self.fault = fault
        super().__init__(("127.0.0.1", 0), _FaultHandler)


class _FaultHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server = cast("_FaultServer", self.server)
        status, code = (
            (403, "AccessDenied") if server.fault == "refused" else (400, "InvalidRequest")
        )
        body = f"<Error><Code>{code}</Code><Message>row read refused</Message></Error>".encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass


@contextlib.contextmanager
def _fault_endpoint(fault: str) -> Iterator[_FaultServer]:
    server = _FaultServer(fault)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert thread.is_alive() is False


@pytest.mark.parametrize(
    "kind", ["unreadable", "other_outputs", "object_missing", "refused", "error"]
)
def test_a_remote_row_miss_is_run_and_named_once(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    made, bucket = _remote_project(tmp_path, request, monkeypatch)
    key = helpers.lock_run_key(made.a, "p/first")
    row_key = keys.run_cache_key(shared._PREFIX, "p/first", key)
    entry = json.loads(shared._local_row(made.a, "p/first"))
    if kind == "unreadable":
        bucket.client.put_object(Bucket=bucket.name, Key=row_key, Body=b"not json")
        cause = "the row cannot be read: Expecting value: line 1 column 1 (char 0)"
    elif kind == "other_outputs":
        (output,) = entry["output_hashes"]
        entry["output_hashes"] = [{**output, "path": "p/other"}]
        bucket.client.put_object(Bucket=bucket.name, Key=row_key, Body=json.dumps(entry).encode())
        cause = "the row names the outputs p/other, and the stage declares p/first"
    elif kind == "object_missing":
        (content_hash,) = shared._output_hashes(made.a, "p/first")
        bucket.client.delete_object(
            Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, content_hash)
        )
        cause = f"the remote lacks the object {content_hash} that the row names"
    elif kind == "refused":
        cause = f"Access denied to read {bucket.remote.url}/ac/p/first/{key}.json. Check AWS credentials"
    else:
        cause = (
            f"S3 read error for {bucket.remote.url}/ac/p/first/{key}.json: An error occurred "
            "(InvalidRequest) when calling the GetObject operation: row read refused"
        )
    with contextlib.ExitStack() as stack:
        if kind in ("refused", "error"):
            server = stack.enter_context(_fault_endpoint(kind))
            monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
        helpers.ok(_cli(made.b, "config", "set", "remote.retries", "0"))
        predicted = _prediction(made.b)
        assert predicted["api"]["p/first"].outcome == "run"
        assert isinstance(predicted, _Predicted)
        assert predicted.api_rows[0]["reason"] == f"No previous run; remote run cache: {cause}"
        warning = f"Stage 'p/first': remote run cache miss at {bucket.remote.url}/ac/p/first/{key}.json: {cause}. The stage runs."
        for proc in predicted.commands.values():
            assert [
                line
                for line in proc.stderr.splitlines()
                if line.startswith("Stage 'p/first': remote run cache miss")
            ] == [warning]
        ran = _run(made.b)
        assert isinstance(ran, _Ran)
        assert [
            line
            for line in ran.stderr.splitlines()
            if line.startswith("Stage 'p/first': remote run cache miss")
        ] == [warning]
        assert_agree(predicted, ran)


def test_an_unreachable_remote_is_run_and_named_once(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    made, bucket = _remote_project(tmp_path, request, monkeypatch)
    helpers.ok(_cli(made.b, "config", "set", "remote.retries", "0"))
    with restores._resetting_server() as (endpoint, requests):
        monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint)
        predicted = _prediction(made.b)
        assert predicted["api"]["p/first"].outcome == "run"
        assert isinstance(predicted, _Predicted)
        for proc in predicted.commands.values():
            assert (
                len(
                    [
                        line
                        for line in proc.stderr.splitlines()
                        if line.startswith("Remote 'origin'")
                    ]
                )
                == 1
            )
        before = len(requests)
        ran = _run(made.b)
        first = f"GET /{bucket.name}/cache/ac/p/first/{helpers.lock_run_key(made.a, 'p/first')}.json HTTP/1.1"
        assert requests[before:] == [first, first]
        assert {name: seen.outcome for name, seen in ran.items()} == dict.fromkeys(
            shared._CHAIN, "run"
        )
        assert isinstance(ran, _Ran)
        assert (
            len([line for line in ran.stderr.splitlines() if line.startswith("Remote 'origin'")])
            == 1
        )
        assert_agree(predicted, ran)


def test_force_is_run(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path)
    _seed(root)
    key = helpers.lock_run_key(root, "test/value")
    predicted = _prediction(root, extra=("--force",))
    _outcome(predicted, {"test/value": "run"})
    _reason(predicted, "test/value", "forced")
    assert predicted["api"]["test/value"].run_key == key
    assert_agree(predicted, _run(root, extra=("--force",)))


def test_a_lock_with_a_rerun_mark_is_run_and_reads_no_row(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path)
    _seed(root)
    path = root / ".pivot/stages/test/value.lock"
    body = yaml.safe_load(path.read_text())
    body["code_manifest"][f"{skip.UNCOVERED_IMPORT_KEY_PREFIX}pipeline"] = "1"
    path.write_text(yaml.safe_dump(body))
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "run"})
    _reason(
        predicted,
        "test/value",
        "Previous run imported modules its fingerprint does not cover: pipeline",
    )
    assert_agree(predicted, _run(root))


@pytest.mark.parametrize("kind", ["incremental", "metric", "unsafe"])
def test_an_incremental_metric_or_unsafe_stage_with_no_matching_lock_reads_no_row(
    tmp_path: pathlib.Path,
    kind: str,
) -> None:
    ordinary_dir = tmp_path / "ordinary"
    ordinary_dir.mkdir()
    ordinary = _project(ordinary_dir)
    _seed(ordinary)
    with state.StateDB(ordinary / ".pivot", readonly=True) as db:
        ((_, body),) = db.list_run_cache_rows()
    entry = run_history.deserialize_run_cache_entry(body)
    root = _project(tmp_path, kind)
    stage = "test/grow" if kind == "incremental" else "test/value"
    (decision,) = _api_rows(root)
    key = decision["run_key"]
    (old_output,) = entry["output_hashes"]
    record = run_history.entry_to_output_hash(old_output)
    assert record is not None
    entry["output_hashes"] = [run_history.output_hash_to_entry(stage, record)]
    destination = cache.get_cache_path(root / ".pivot/cache/files", record["hash"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        cache.get_cache_path(ordinary / ".pivot/cache/files", record["hash"]), destination
    )
    output = root / f"data/{stage}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("a")
    # This external row came from an ordinary run, not from the ineligible stage's writer.
    with state.StateDB(root / ".pivot") as db:
        db.apply_deferred_writes(
            stage,
            types.DeferredWrites(
                run_cache_input_hash=run_history.local_run_cache_key(key),
                run_cache_entry=entry,
            ),
        )
    predicted = _prediction(root)
    _outcome(predicted, {stage: "run"})
    assert_agree(predicted, _run(root, extra=("--allow-uncached-incremental",)))


def _assert_refused(
    root: pathlib.Path, stage: str, reason: str, *, missing_input: str | None = None
) -> None:
    runs: list[tuple[str, ...]] = [("--json",), ("--dry-run", "--json"), ("--explain",)]
    if missing_input is not None:
        # The leave-out dry run leaves out the stage, so every stage, and refuses with its words
        runs.append(("--all", "--keep-going", "--dry-run", "--json"))
    for options in runs:
        proc = _cli(root, "repro", *options)
        assert proc.returncode == 1
        events = helpers.jsonl_events(proc.stdout) if options == ("--json",) else []
        assert [event for event in events if event["type"] == "stage_start"] == []
        lines = (proc.stdout + proc.stderr).splitlines()
        if missing_input is not None:
            expected = (
                f"Stage '{stage}' depends on input '{missing_input}' "
                f"(path {missing_input}), which does not exist"
            )
            assert expected in proc.stderr, proc.stderr
        else:
            assert [line.strip() for line in lines if line.strip().startswith(f"- {stage}:")] == [
                f"- {stage}: {reason}"
            ]


def test_a_missing_dependency_is_cannot_run_and_refused_before_any_stage(
    tmp_path: pathlib.Path,
) -> None:
    root = _project(tmp_path, "input")
    (root / "data/raw/input.txt").unlink()
    predicted = _prediction(root)
    for surface in ("status", "status_explain", "rpc", "api"):
        assert predicted[surface] == {"test/read": Seen("cannot_run", None, [])}
    _reason(predicted, "test/read", "Missing deps: data/raw/input.txt")
    _assert_refused(
        root, "test/read", "Missing deps: data/raw/input.txt", missing_input="data/raw/input.txt"
    )


@pytest.mark.parametrize("record", ["pvt", "lock"])
def test_dry_run_allow_missing_decides_a_missing_dependency_as_if_it_were_back(
    tmp_path: pathlib.Path, record: str
) -> None:
    root = _project(tmp_path, "input")
    _seed(root)
    if record == "pvt":
        helpers.ok(_cli(root, "track", "data/raw/input.txt"))
    expected = _prediction(root)
    raw = root / "data/raw/input.txt"
    raw.unlink()
    predicted = _prediction(root, extra=("--allow-missing",))
    for rows in predicted.values():
        assert rows == expected["api"]
    raw.write_text("a")
    assert_agree(predicted, _run(root))


def test_an_unreadable_dependency_is_cannot_run(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path, "input")
    raw = root / "data/raw/input.txt"
    raw.unlink()
    os.mkfifo(raw)
    predicted = _prediction(root)
    _outcome(predicted, {"test/read": "cannot_run"})
    for rows in predicted.values():
        assert rows["test/read"].run_key is None
    assert isinstance(predicted, _Predicted)
    reason = "Unreadable deps: data/raw/input.txt (a FIFO, not a file)"
    _reason(predicted, "test/read", reason)
    ran = _cli(root, "repro", "--json")
    assert ran.returncode == 1
    assert [
        event for event in helpers.jsonl_events(ran.stdout) if event["type"] == "stage_start"
    ] == []


def test_params_that_do_not_validate_are_cannot_run(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path)
    _params(root, {"test/value": {"value": {}}})
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "cannot_run"})
    for rows in predicted.values():
        assert rows["test/value"].run_key is None
    ran = _run(root)
    assert_agree(predicted, ran)
    assert isinstance(ran, _Ran)
    assert [event for event in ran.events if event["type"] == "stage_start"] == []
    assert isinstance(predicted, _Predicted)
    with pytest.raises(pydantic.ValidationError) as invalid:
        _Params.model_validate({"value": {}})
    _reason(
        predicted,
        "test/value",
        "Invalid params.yaml:\n" + parameters.describe_validation_error(_Params, invalid.value),
    )


def test_params_too_deep_to_serialize_are_refused_before_any_write(
    tmp_path: pathlib.Path,
) -> None:
    """Params nested past pydantic's serialization depth: every surface names the stage
    cannot_run with no run key, for the one refusal, and the run refuses it before it starts the
    stage or writes a project file, its artifact locks' flock files included."""
    refusal = "Parameters for stage 'test/value' are nested too deep to serialize"
    root = _project(tmp_path, "deep")
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "cannot_run"})
    for rows in predicted.values():
        assert rows["test/value"].run_key is None
    # A prediction's decision that raises is the walk's failed explanation (`status`)
    _reason(predicted, "test/value", f"Error: {refusal}")
    before = params_tests._helper_project_files(root)
    ran = _run(root)
    assert params_tests._helper_project_files(root) == before
    assert_agree(predicted, ran)
    assert isinstance(ran, _Ran)
    assert [event for event in ran.events if event["type"] == "stage_start"] == []
    (completed,) = [event for event in ran.events if event["type"] == "stage_complete"]
    assert completed["reason"] == refusal
    assert f"Stage test/value failed: {refusal}" in ran.stderr.splitlines(), ran.stderr
    assert isinstance(predicted, _Predicted)
    for proc in predicted.commands.values():
        assert "private-leaf" not in proc.stdout + proc.stderr
    assert "private-leaf" not in ran.stderr


def test_a_restart_proof_is_cannot_run_and_refused_before_any_stage(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _project(tmp_path, "incremental")
    _seed(root)
    path = root / ".pivot/stages/test/grow.lock"
    body = yaml.safe_load(path.read_text())
    body.update(body.pop("records", {}))
    body["schema_version"] = 2
    path.write_text(yaml.safe_dump(body, sort_keys=False))
    monkeypatch.chdir(root)
    stage_lock = lock.StageLock("test/grow", pathlib.Path(".pivot/stages"))
    reason = lock.restarted_reason(
        stage_lock, [pathlib.Path(".pivot/stages/test/grow.incremental")]
    )
    predicted = _prediction(root)
    for surface in ("status", "status_explain", "rpc", "api"):
        assert predicted[surface]["test/grow"].outcome == "cannot_run"
    _reason(predicted, "test/grow", f"Refused: {reason}")
    _assert_refused(root, "test/grow", reason)


def _missing_read(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    index: str = "absent",
) -> pathlib.Path:
    root = _project(tmp_path, "hash")
    remote = shared._remote_for(request, "s3")
    for name, value in remote.env.items():
        monkeypatch.setenv(name, value)
    helpers.ok(_cli(root, "config", "set", "remotes.origin", remote.url))
    helpers.ok(_cli(root, "config", "set", "default_remote", "origin"))
    snapshot = root / "snapshot.txt"
    snapshot.write_text("snapshot")
    helpers.ok(_cli(root, "track", "snapshot.txt"))
    tracked = yaml.safe_load((root / "snapshot.txt.pvt").read_text())
    content_hash = tracked["hash"]
    (root / "data/raw/pin.txt").write_text(content_hash)
    _seed(root)
    helpers.ok(_cli(root, "push"))
    snapshot.unlink()
    (root / "snapshot.txt.pvt").unlink()
    (root / ".gitignore").write_text("/data/test/\n__pycache__/\n")
    helpers.ok(helpers.run_cli(root, _home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, _home(root), "git", "commit", "-qm", "run"))
    cold = tmp_path / "fresh"
    helpers.ok(helpers.run_cli(tmp_path, _home(root), "git", "clone", "-q", str(root), str(cold)))
    output = cold / "data/test/read.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "data/test/read.txt", output)
    if index != "absent":
        with state.StateDB(cold / ".pivot") as db:
            db.remote_set_url("origin", remote.url if index == "indexed" else remote.url + "-other")
            db.remote_hashes_add("origin", [content_hash])
    return cold


@pytest.mark.parametrize("index_state", ["absent", "other_url"])
def test_absent_objects_read_by_hash_are_run(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    index_state: str,
) -> None:
    root = _missing_read(tmp_path, request, monkeypatch, index=index_state)
    predicted = _prediction(root)
    _outcome(predicted, {"test/read": "run"})
    assert isinstance(predicted, _Predicted)
    for surface in ("status", "status_explain", "rpc"):
        assert predicted.rows[surface]["test/read"]["recovery"] == "pull_reads"
    assert_agree(predicted, _run(root))


def test_dry_run_allow_missing_with_absent_objects_read_by_hash_is_run(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _missing_read(tmp_path, request, monkeypatch)
    predicted = _prediction(root, extra=("--allow-missing",))
    _outcome(predicted, {"test/read": "run"})
    assert_agree(predicted, _run(root))


def test_read_objects_known_on_the_current_remote_are_skip(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _missing_read(tmp_path, request, monkeypatch, index="indexed")
    with restores._resetting_server() as (endpoint, requests):
        monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint)
        predicted = _prediction(root)
        _outcome(predicted, {"test/read": "skip"})
        _reason(predicted, "test/read", "unchanged")
        assert isinstance(predicted, _Predicted)
        for surface in ("status", "status_explain", "rpc"):
            assert "recovery" not in predicted.rows[surface]["test/read"]
        assert_agree(predicted, _run(root))
        assert requests == []


def test_a_chain_below_a_stage_that_runs_waits(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path, "chain")
    _seed(root)
    _params(root, {"test/a": {"value": "new"}})
    predicted = _prediction(root)
    for rows in predicted.values():
        assert rows["test/b"] == Seen("waits", None, ["test/a"])
        assert rows["test/c"] == Seen("waits", None, ["test/b"])
        assert rows["test/a"].outcome == "run"
    assert_agree(predicted, _run(root))


def test_a_mapped_stage_whose_producer_is_not_current_waits(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path, "mapped")
    _seed(root)
    _params(root, {"test/plan": {"value": "a c"}})
    predicted = _prediction(root)
    _outcome(predicted, {"test/plan": "run", "test/read": "waits"})
    for rows in predicted.values():
        assert rows["test/read"] == Seen("waits", None, ["test/plan"])
    assert isinstance(predicted, _Predicted)
    assert predicted.rows["status"]["test/read"]["status"] == "not_expanded"
    assert_agree(predicted, _run(root))
    after = _api_rows(root)
    assert [row["stage"] for row in after] == ["test/plan", "test/read@a", "test/read@c"]


@pytest.mark.parametrize("producer", ["current", "row"])
def test_a_mapped_stage_whose_producer_is_current_or_restored_from_a_row_is_expanded(
    tmp_path: pathlib.Path, producer: str
) -> None:
    if producer == "row":
        root, _ = _local_row_project(tmp_path, "mapped")
    else:
        root = _project(tmp_path, "mapped")
        _seed(root)
    predicted = _prediction(root)
    assert set(predicted["api"]) == {"test/plan", "test/read@a", "test/read@b"}
    assert predicted["api"]["test/plan"].outcome == ("run_cache" if producer == "row" else "skip")
    assert_agree(predicted, _run(root))


def test_pivot_run_after_an_upstream_output_edited_by_hand_is_run(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path, "chain")
    _seed(root)
    output = root / "data/test/a.txt"
    output.unlink()
    output.write_text("hand edited")
    repro = _prediction(root)
    _outcome(repro, {"test/a": "restore", "test/b": "skip", "test/c": "skip"})
    predicted = _prediction(root, targets=["test/b"], run_mode=True)
    _outcome(predicted, {"test/b": "run"})
    assert_agree(predicted, _run(root, targets=["test/b"], run_mode=True))
    assert output.read_text() == "hand edited"


def _commit_project(tmp_path: pathlib.Path) -> pathlib.Path:
    root = _project(tmp_path)
    path = root / "pipeline.py"
    text = path.read_text().replace(
        "    value_out = value(params=_Params())",
        "".join(
            f'    with pipeline.variant("{variant}"):\n        value(params=_Params())\n'
            for variant in ("skip", "restore", "run", "row")
        ).rstrip(),
    )
    path.write_text(text)
    _seed(root)
    _params(root, {"test/value@row": {"value": "b"}})
    _seed(root)
    _params(root, {"test/value@row": {"value": "a"}, "test/value@run": {"value": "new"}})
    output = root / "data/test/value@restore.txt"
    output.unlink()
    output.write_text("hand edited")
    return root


def test_commit_with_no_stage_named_commits_what_the_decision_does_not_skip_or_restore(
    tmp_path: pathlib.Path,
) -> None:
    root = _commit_project(tmp_path)
    rows = _api_rows(root, run_mode=True)
    assert {row["stage"]: row["outcome"] for row in rows} == {
        "test/value@skip": "skip",
        "test/value@restore": "restore",
        "test/value@run": "run",
        "test/value@row": "run_cache",
    }
    expected = {row["stage"] for row in rows if row["outcome"] not in ("skip", "restore")}
    _compare_copy(_prediction(root))
    proc = _cli(root, "commit")
    helpers.ok(proc)
    assert {line.strip() for line in proc.stdout.splitlines() if line.startswith("  ")} == expected


def test_commit_commits_a_stage_with_a_no_commit_record(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path)
    _seed(root)
    _seed(root, "--force", "--no-commit")
    rows = _api_rows(root, run_mode=True)
    assert [(row["stage"], row["outcome"]) for row in rows] == [("test/value", "skip")]
    _compare_copy(_prediction(root))
    proc = _cli(root, "commit")
    helpers.ok(proc)
    assert proc.stdout.splitlines() == ["Committed 1 stage(s):", "  test/value"]


def test_verify_passes_only_skip_and_restore(tmp_path: pathlib.Path) -> None:
    root = _commit_project(tmp_path)
    predicted = _prediction(root)
    _outcome(
        predicted,
        {
            "test/value@skip": "skip",
            "test/value@restore": "restore",
            "test/value@run": "run",
            "test/value@row": "run_cache",
        },
    )
    for target in ("test/value@skip", "test/value@restore"):
        proc = _cli(root, "verify", target, "--json")
        helpers.ok(proc)
        assert [
            (row["name"], row["status"], row["reason"]) for row in json.loads(proc.stdout)["stages"]
        ] == [(target, "passed", "")]
    for target, reason in (
        ("test/value@row", "Lock does not match: Params changed"),
        ("test/value@run", "Params changed"),
    ):
        proc = _cli(root, "verify", target, "--json")
        assert proc.returncode == 1
        assert [
            (row["name"], row["status"], row["reason"]) for row in json.loads(proc.stdout)["stages"]
        ] == [(target, "failed", reason)]
    assert_agree(predicted, _run(root))


def test_verify_allow_missing_passes_outputs_only_on_the_remote(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    made, bucket = _remote_project(tmp_path, request, monkeypatch, asked=False, length=2)
    # Commit locks and listings, but not ignored data or the local object store.
    helpers.ok(helpers.run_cli(made.a, made.home, "git", "add", ".pivot/stages"))
    helpers.ok(
        helpers.run_cli(
            made.a,
            made.home,
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "commit",
            "-qm",
            "locks",
        )
    )
    cold = tmp_path / "cold"
    helpers.ok(helpers.run_cli(tmp_path, made.home, "git", "clone", "-q", str(made.a), str(cold)))
    predicted = _prediction(cold)
    assert predicted["api"]["p/first"].outcome == "run"
    proc = _cli(cold, "verify", "--allow-missing")
    helpers.ok(proc)
    _compare_copy(predicted)
    (lost,) = shared._output_hashes(made.a, "p/first")
    bucket.client.delete_object(Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, lost))
    failed = _cli(cold, "verify", "--allow-missing", "--json")
    assert failed.returncode == 1
    first = {row["name"]: row for row in json.loads(failed.stdout)["stages"]}["p/first"]
    assert first["missing_files"] == ["data/p/first.txt"]
