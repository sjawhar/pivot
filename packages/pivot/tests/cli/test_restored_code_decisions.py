from __future__ import annotations

import functools
import json
import re
import shutil
import signal
import subprocess
import time
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import anyio
import pytest
import xxhash

from pivot import unix_socket
from pivot.storage import cache, lock
from tests import helpers
from tests.cli import map_removal_project
from tests.cli import test_checkout_missing_predictions as checkout
from tests.cli import test_removal_read_view as removal
from tests.cli import test_shared_run_cache as shared
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Mapping


_UPSTREAM = "data/p/u.txt"
_CONSUMER = "p/n"
_RESTORED = "seed\nu\n"
_EDITED = "edited by hand\n"
_INSTANCE = "data/demo/n/sub@x"
_INSIDE = f"{_INSTANCE}/meta.txt"
_OUTSIDE = "data/keep/meta.txt"
_META_HASH = xxhash.xxh64(b"m\n").hexdigest()

_HEADER = """\
from pivot import Pipeline, no_fingerprint, stage


@stage
def u(raw: str) -> str:
    return raw + 'u\\n'


"""
_CONSUMER_CODE = """\
@stage
@no_fingerprint(code_deps=[DECLARED])
def n(raw: str) -> str:
    return raw.upper()


with Pipeline("p") as pipeline:
    n(u(pipeline.input("seed.txt")))
"""
_INPUT_READER = """\
@stage
def r(seen: pathlib.Path) -> dict[str, int]:
    return {"size": len(seen.read_bytes())}
"""
_CODE_READER = """\
@stage
@no_fingerprint(code_deps=[DECLARED])
def c(raw: str) -> str:
    return raw.upper()
"""


class _Prediction(NamedTuple):
    decisions: dict[str, agreement.Seen]
    reasons: dict[str, str]
    stderr: str
    removed: list[str] | None = None


class _Consumer(NamedTuple):
    stage: str
    declared: str
    definition: str
    call: str
    tracked: bool
    outcome: str
    reason: str | None


_REMOVED_INPUT = _Consumer(
    "demo/r",
    _INSIDE,
    _INPUT_READER,
    'r(pipeline.input("meta", path=DECLARED, t=pathlib.Path))',
    True,
    "cannot_run",
    "Missing deps: meta",
)
_REMOVED_CODE = _Consumer(
    "demo/c",
    _INSIDE,
    _CODE_READER,
    'c(pipeline.input("seed.txt"))',
    True,
    "cannot_run",
    f"Stage 'demo/c': fingerprinting failed: code file not found: {_INSIDE}",
)
_OUTSIDE_INPUT = _REMOVED_INPUT._replace(declared=_OUTSIDE, outcome="skip", reason=None)
_OUTSIDE_CODE = _REMOVED_CODE._replace(declared=_OUTSIDE, outcome="skip", reason=None)
_PLAIN_CODE = _OUTSIDE_CODE._replace(tracked=False)


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "restored-code-decision-projects")


def _helper_upstream_seed(declared: str, directory: pathlib.Path) -> None:
    root, _ = helpers.git_project(directory)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "seed.txt").write_text("seed\n")
    (raw / "helper.txt").write_text("user helper\n")
    pipeline = root / "pipeline.py"
    pipeline.write_text(
        _HEADER + 'with Pipeline("p") as pipeline:\n    u(pipeline.input("seed.txt"))\n'
    )
    agreement._seed(root)
    pipeline.write_text(_HEADER + _CONSUMER_CODE.replace("DECLARED", repr(declared)))
    agreement._seed(root)
    assert shared._lock_data(root, _CONSUMER)["code_manifest"][f"file:{declared}"] == (
        xxhash.xxh64((root / declared).read_bytes()).hexdigest()
    )


def _helper_upstream_project(
    projects: helpers.SharedProjects, directory: pathlib.Path, declared: str
) -> pathlib.Path:
    root, _ = projects.git_project(
        f"upstream-{'own' if declared == _UPSTREAM else 'outside'}",
        functools.partial(_helper_upstream_seed, declared),
        directory,
    )
    assert (root / _UPSTREAM).read_text() == _RESTORED
    return root


def _helper_copy(root: pathlib.Path, directory: pathlib.Path) -> pathlib.Path:
    helpers.copy_tree(root.parent, directory)
    return directory / "project"


def _helper_text_reasons(stderr: str) -> dict[str, str]:
    reasons = dict[str, str]()
    for block in re.split(r"(?:^|\n)Stage: ", stderr)[1:]:
        name, _, body = block.partition("\n")
        reason = re.search(r"^  Reason: (.+)$", body, re.MULTILINE)
        if reason is not None:
            reasons[name] = reason[1]
    return reasons


def _helper_command_predictions(
    root: pathlib.Path, command: tuple[str, ...]
) -> dict[str, _Prediction]:
    dry = agreement._cli(root, *command, "--dry-run", "--json")
    explain = agreement._cli(root, *command, "--explain")
    helpers.ok(dry)
    helpers.ok(explain)
    document = json.loads(dry.stdout)
    rows = document["stages"]
    return {
        "dry_run": _Prediction(
            {name: agreement._seen(row) for name, row in rows.items()},
            {name: row["reason"].split("\n", 1)[0] for name, row in rows.items()},
            dry.stderr,
            sorted(document["would_remove"] if "would_remove" in document else []),
        ),
        "explain": _Prediction(
            agreement._text_rows(explain.stderr),
            _helper_text_reasons(explain.stderr),
            explain.stderr,
        ),
    }


def _helper_ordinary_predictions(root: pathlib.Path) -> dict[str, _Prediction]:
    predictions = _helper_command_predictions(root, ("repro",))
    api_rows = agreement._api_rows(root)
    with agreement._loaded(root) as pipeline:
        rpc_rows = anyio.run(agreement._rpc_rows, pipeline, [row["stage"] for row in api_rows])
    for name, rows in (
        ("api", {row["stage"]: row for row in api_rows}),
        ("rpc", rpc_rows),
    ):
        predictions[name] = _Prediction(
            {stage: agreement._seen(row, row["waits_on"]) for stage, row in rows.items()},
            {stage: row["reason"].split("\n", 1)[0] for stage, row in rows.items()},
            "",
        )
    for name, options in (("status", ()), ("status_explain", ("--explain",))):
        proc = agreement._cli(root, "status", *options, "--json")
        helpers.ok(proc)
        rows = json.loads(proc.stdout)["stages"]
        predictions[name] = _Prediction(
            {row["name"]: agreement._seen(row, row["upstream_stale"]) for row in rows},
            {row["name"]: row["reason"].split("\n", 1)[0] for row in rows},
            proc.stderr,
        )
    return predictions


def _helper_run(root: pathlib.Path, command: tuple[str, ...]) -> agreement._Ran:
    proc = agreement._cli(root, *command, "--json")
    events = helpers.jsonl_events(proc.stdout)
    # Fail-fast cancels an unvisited stage without making a skip decision for it.
    decided_events = [
        event
        for event in events
        if event["type"] != "stage_complete" or event["status"] != "cancelled"
    ]
    ran = agreement._Ran(
        subprocess.CompletedProcess(
            proc.args, proc.returncode, "\n".join(map(json.dumps, decided_events)), proc.stderr
        )
    )
    ran.events = events
    return ran


def _helper_assert_predictions(predictions: dict[str, _Prediction], ran: agreement._Ran) -> None:
    completed = {event["stage"]: event for event in ran.events if event["type"] == "stage_complete"}
    cancelled = {name for name, event in completed.items() if event["status"] == "cancelled"}
    for surface, prediction in predictions.items():
        assert set(prediction.decisions) == set(ran) | cancelled, (surface, prediction, ran.events)
        assert {name: prediction.decisions[name] for name in ran} == dict(ran), (
            surface,
            prediction,
            ran.events,
        )
        for name, seen in ran.items():
            if seen.outcome == "cannot_run":
                assert prediction.reasons[name] == completed[name]["reason"].split("\n", 1)[0], (
                    surface,
                    prediction,
                    completed[name],
                )
        assert helpers.skipping_lines(prediction.stderr) == helpers.skipping_lines(ran.stderr), (
            surface
        )
        if prediction.removed is not None:
            assert prediction.removed == removal._removed(ran), surface


@pytest.mark.parametrize(
    ("change", "drop_lock", "declared", "upstream_outcome"),
    [
        pytest.param("delete", False, _UPSTREAM, "restore", id="deleted-output"),
        pytest.param("edit", False, _UPSTREAM, "restore", id="edited-output"),
        pytest.param("edit", True, _UPSTREAM, "run_cache", id="local-row"),
        pytest.param("edit", False, "data/raw/helper.txt", "restore", id="outside-code-file"),
    ],
)
def test_predictions_use_the_code_file_an_upstream_restore_writes(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    change: str,
    drop_lock: bool,
    declared: str,
    upstream_outcome: str,
) -> None:
    root = _helper_upstream_project(projects, tmp_path / "plain", declared)
    committed = shared._lock_data(root, _CONSUMER)["code_manifest"]
    output = root / _UPSTREAM
    output.unlink()
    if change == "edit":
        output.write_text(_EDITED)
    if drop_lock:
        (root / ".pivot" / "stages" / "p" / "u.lock").unlink()
    keep_root = _helper_copy(root, tmp_path / "keep")
    leave_root = _helper_copy(root, tmp_path / "leave")

    ordinary = _helper_ordinary_predictions(root)
    keep = _helper_command_predictions(keep_root, ("repro", "--keep-going"))
    leave = _helper_command_predictions(leave_root, ("repro", "--all", "--keep-going"))
    runs = [
        _helper_run(root, ("repro",)),
        _helper_run(keep_root, ("repro", "--keep-going")),
        _helper_run(leave_root, ("repro", "--all", "--keep-going")),
    ]

    for copied, ran in zip((root, keep_root, leave_root), runs, strict=True):
        assert ran["p/u"].outcome == upstream_outcome, ran
        assert ran[_CONSUMER] == agreement.Seen("skip", ran[_CONSUMER].run_key, []), ran
        assert ran[_CONSUMER].run_key is not None
        assert (copied / _UPSTREAM).read_text() == _RESTORED
        assert shared._lock_data(copied, _CONSUMER)["code_manifest"] == committed
    _helper_assert_predictions(ordinary, runs[0])
    _helper_assert_predictions(keep, runs[1])
    _helper_assert_predictions(leave, runs[2])


def _helper_removal_seed(directory: pathlib.Path) -> None:
    root, home = helpers.git_project(directory)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "plan.yaml").write_text("x: 1\n")
    (raw / "seed.txt").write_text("seed\n")
    (root / "pipeline.py").write_text(checkout._SUB_MAPPED_CODE)
    agreement._seed(root)
    helpers.ok(agreement._cli(root, "repro", "--no-commit", "--force", "demo/n/sub@x"))
    (root / ".pivot" / "stages" / "demo" / "n" / "sub@x.lock").unlink()
    map_removal_project.move_state_dir(root, home)
    shutil.rmtree(root / "data" / "demo" / "n" / "plan")
    (root / "data" / "demo" / "n" / "notes.txt").write_text("notes")
    (root / "pipeline.py").write_text(checkout._SUB_PLAIN_CODE)
    instance = root / _INSTANCE
    aside = directory / "aside"
    instance.rename(aside)
    agreement._seed(root, "demo/listed")
    aside.rename(instance)


def _helper_removed_project(
    projects: helpers.SharedProjects, directory: pathlib.Path, consumer: _Consumer
) -> pathlib.Path:
    root, _ = projects.git_project("removed-instance", _helper_removal_seed, directory)
    if consumer.declared == _OUTSIDE:
        path = root / _OUTSIDE
        path.parent.mkdir(parents=True)
        path.write_text("m\n")
        if consumer.tracked:
            path.with_name("meta.txt.pvt").write_text(checkout._META_PVT)
    code = checkout._SUB_PLAIN_CODE.replace(
        "from pivot import Pipeline, loaders, plot, stage",
        "from pivot import Pipeline, loaders, no_fingerprint, plot, stage",
    )
    code = code.replace(
        'with Pipeline("demo/n") as inner:',
        consumer.definition.replace("DECLARED", repr(consumer.declared))
        + '\n\nwith Pipeline("demo/n") as inner:',
    )
    marker = '    listed(pipeline.input("n", path="data/demo/n", t=pathlib.Path))\n'
    code = code.replace(
        marker, marker + "    " + consumer.call.replace("DECLARED", repr(consumer.declared)) + "\n"
    )
    (root / "pipeline.py").write_text(code)
    agreement._seed(root, consumer.stage)
    locked = lock.StageLock(consumer.stage, root / ".state" / "stages").read(foresee=None)
    assert locked is not None
    if consumer.stage == "demo/c":
        assert locked["code_manifest"][f"file:{consumer.declared}"] == _META_HASH
    else:
        assert [record["hash"] for record in locked["dep_hashes"].values()] == [_META_HASH]
    (root / _INSIDE).unlink()
    if consumer.declared == _OUTSIDE and consumer.tracked:
        (root / _OUTSIDE).unlink()
    assert (root / _INSTANCE / "meta.txt.pvt").read_text() == checkout._META_PVT
    assert not (root / _INSIDE).exists()
    assert cache.get_cache_path(root / ".pivot" / "cache" / "files", _META_HASH).is_file()
    assert not (root / ".pivot" / "stages" / "demo" / "n" / "sub@x.lock").exists()
    return root


@pytest.mark.parametrize(
    "consumer",
    [
        pytest.param(_REMOVED_INPUT, id="removed-input"),
        pytest.param(_REMOVED_CODE, id="removed-code-file"),
        pytest.param(_OUTSIDE_INPUT, id="outside-tracked-input"),
        pytest.param(_OUTSIDE_CODE, id="outside-tracked-code-file"),
        pytest.param(_PLAIN_CODE, id="outside-plain-code-file"),
    ],
)
def test_predictions_apply_instance_removal_after_tracked_file_restore(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, consumer: _Consumer
) -> None:
    root = _helper_removed_project(projects, tmp_path / "plain", consumer)
    keep_root, leave_root, single_root = (
        _helper_copy(root, tmp_path / name) for name in ("keep", "leave", "single")
    )
    commands = (
        (root, ("repro", "--checkout-missing")),
        (keep_root, ("repro", "--checkout-missing", "--keep-going")),
        (leave_root, ("repro", "--all", "--keep-going", "--checkout-missing")),
        (single_root, ("run", consumer.stage, "--checkout-missing")),
    )
    predicted = [_helper_command_predictions(copied, command) for copied, command in commands]
    runs = [_helper_run(copied, command) for copied, command in commands]

    for copied, ran in zip((root, keep_root, leave_root), runs[:3], strict=True):
        assert ran[consumer.stage].outcome == consumer.outcome, ran.events
        assert ran.returncode == (1 if consumer.outcome == "cannot_run" else 0), ran.stderr
        assert removal._removed(ran) == ["demo/n/sub@x"], ran.events
        assert not (copied / _INSTANCE).exists()
        assert [
            line.removeprefix("Restored tracked file: ")
            for line in ran.stderr.splitlines()
            if line.startswith("Restored tracked file: ")
        ] == [
            str(copied / path)
            for path in sorted(
                [_INSIDE, _OUTSIDE]
                if consumer.declared == _OUTSIDE and consumer.tracked
                else [_INSIDE]
            )
        ], ran.stderr
        if consumer.reason is not None:
            assert removal._completed(ran, consumer.stage)["reason"] == consumer.reason
        if consumer.declared == _OUTSIDE:
            assert (copied / _OUTSIDE).read_text() == "m\n"
    single = runs[3]
    assert single.returncode == 0, single.stderr
    assert single[consumer.stage].outcome == "skip", single.events
    assert removal._removed(single) == []
    assert (single_root / _INSIDE).read_text() == "m\n"
    for predictions, ran in zip(predicted, runs, strict=True):
        _helper_assert_predictions(predictions, ran)


@pytest.mark.parametrize("missing", [True, False], ids=["restored-directory", "present-directory"])
def test_a_directory_code_dependency_keeps_its_kind_error_after_restore(
    tmp_path: pathlib.Path, missing: bool
) -> None:
    directory = tmp_path / "plain"
    directory.mkdir()
    root, home = helpers.git_project(directory)
    (root / "pipeline.py").write_text('from pivot import Pipeline\npipeline = Pipeline("p")\n')
    tracked = root / "trk"
    tracked.mkdir()
    members = {"a.txt": "one\n", "b.txt": "two\n"}
    for name, text in members.items():
        (tracked / name).write_text(text)
    helpers.ok(helpers.run_pivot(root, home, "track", "trk"))
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "seed.txt").write_text("seed\n")
    (root / "pipeline.py").write_text(
        """\
from pivot import Pipeline, no_fingerprint, stage


@stage
@no_fingerprint(code_deps=['trk'])
def c(raw: str) -> str:
    return raw.upper()


with Pipeline("p") as pipeline:
    c(pipeline.input("seed.txt"))
"""
    )
    if missing:
        shutil.rmtree(tracked)

    roots = [root, *(_helper_copy(root, tmp_path / name) for name in ("keep", "leave", "single"))]
    commands = (
        ("repro", "--checkout-missing"),
        ("repro", "--keep-going", "--checkout-missing"),
        ("repro", "--all", "--keep-going", "--checkout-missing"),
        ("run", "p/c", "--checkout-missing"),
    )
    predictions = [
        _helper_command_predictions(copied, command)
        for copied, command in zip(roots, commands, strict=True)
    ]
    runs = [
        agreement._Ran(agreement._cli(copied, *command, "--json"))
        for copied, command in zip(roots, commands, strict=True)
    ]

    for copied, predicted, ran in zip(roots, predictions, runs, strict=True):
        assert ran.returncode == 1, ran.stderr
        assert ran["p/c"] == agreement.Seen("cannot_run", None, []), ran.events
        assert {path.name: path.read_text() for path in (copied / "trk").iterdir()} == members
        assert removal._completed(ran, "p/c")["reason"] == (
            f"Stage 'p/c': fingerprinting failed: [Errno 21] Is a directory: '{copied / 'trk'}'"
        )
        _helper_assert_predictions(predicted, ran)


async def _helper_rpc(
    path: pathlib.Path, method: str, params: Mapping[str, object]
) -> dict[str, Any]:
    request = {"jsonrpc": "2.0", "method": method, "params": params, "id": 1}
    with anyio.fail_after(10):
        async with await unix_socket.connect_unix(path) as stream:
            await stream.send(json.dumps(request).encode() + b"\n")
            chunks = bytearray()
            while not chunks.endswith(b"\n"):
                chunks.extend(await stream.receive(65536))
    return json.loads(chunks)


def _helper_startup_events(
    path: pathlib.Path, process: subprocess.Popen[bytes], logs: tuple[pathlib.Path, pathlib.Path]
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + 60
    events = list[dict[str, Any]]()
    version = 0
    active = False
    while time.monotonic() < deadline:
        assert process.poll() is None, [log.read_text() for log in logs]
        try:
            response = anyio.run(_helper_rpc, path, "events_since", {"version": version})
        except (FileNotFoundError, ConnectionRefusedError):
            time.sleep(0.05)
            continue
        assert "result" in response, response
        result = response["result"]
        version = result["version"]
        for wrapped in result["events"]:
            event = wrapped["event"]
            events.append(event)
            if event["type"] == "engine_state_changed":
                if event["state"] == "active":
                    active = True
                elif event["state"] == "idle" and active:
                    return events
        time.sleep(0.05)
    raise AssertionError([log.read_text() for log in logs])


def test_watch_startup_uses_restored_code_bytes_and_keeps_their_lock_digest(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    root = _helper_upstream_project(projects, tmp_path / "session", _UPSTREAM)
    manifest = shared._lock_data(root, _CONSUMER)["code_manifest"]
    assert manifest[f"file:{_UPSTREAM}"] == xxhash.xxh64(_RESTORED.encode()).hexdigest()
    output = root / _UPSTREAM
    output.unlink()
    output.write_text(_EDITED)
    one_shot = _helper_copy(root, tmp_path / "one-shot")
    reference = agreement._run(one_shot)
    assert reference[_CONSUMER].outcome == "skip"
    logs = (tmp_path / "serve.stdout", tmp_path / "serve.stderr")
    with logs[0].open("wb") as stdout, logs[1].open("wb") as stderr:
        process = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--serve"],
            cwd=root,
            env=helpers.cli_env(root.parent / "home"),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
        )
        try:
            events = _helper_startup_events(root / ".pivot" / "agent.sock", process, logs)
            explained = anyio.run(
                _helper_rpc, root / ".pivot" / "agent.sock", "explain", {"stage": _CONSUMER}
            )
            assert process.poll() is None
        finally:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
    completed = {event["stage"]: event for event in events if event["type"] == "stage_completed"}
    assert completed["p/u"]["outcome"] == "restore", events
    assert (root / _UPSTREAM).read_text() == _RESTORED
    assert shared._lock_data(root, _CONSUMER)["code_manifest"] == manifest
    assert {stage: agreement._seen(event, []) for stage, event in completed.items()} == dict(
        reference
    ), events
    assert completed[_CONSUMER]["status"] == "cached", completed
    after = agreement._run(root)
    assert after[_CONSUMER].outcome == "skip", after
    assert "result" in explained, explained
    row = cast("dict[str, Any]", explained["result"])
    assert agreement._seen(row, row["waits_on"]) == after[_CONSUMER], row
    assert shared._lock_data(root, _CONSUMER)["code_manifest"][f"file:{_UPSTREAM}"] == (
        xxhash.xxh64((root / _UPSTREAM).read_bytes()).hexdigest()
    )
