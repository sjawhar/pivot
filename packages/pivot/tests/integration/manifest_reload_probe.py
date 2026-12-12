from __future__ import annotations

import functools
import json
import os
import pathlib
import sys
from typing import TYPE_CHECKING, TypedDict, cast

import anyio

from pivot import discovery, fingerprint, metrics, state_dir
from pivot.config import io as config_io
from pivot.engine import engine
from pivot.engine import types as engine_types
from pivot.storage import state

if TYPE_CHECKING:
    from anyio.streams.memory import MemoryObjectSendStream

    from pivot.registry import PipelineLike


_PIPELINE = """\
from pivot import Pipeline, stage

import stage_helpers


@stage
def process(value: str) -> str:
    return stage_helpers.transform(value)


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt", t=str))
"""

_INITIAL_HELPER = "def transform(value: str) -> str:\n    return value.upper()\n"
_REPLACEMENT_HELPER = (
    'def transform(value: str) -> str:\n    return "replacement:" + value.upper()\n'
)
_RELINK = """\
import pathlib

pathlib.Path("state.relinked").symlink_to("s2")
pathlib.Path("state.relinked").replace("state")
"""
_CONFIG_EDIT = """\
import pathlib

pathlib.Path(".pivot/config.yaml").write_text("core:\\n  state_dir: s2\\n")
"""


class Candidate(TypedDict):
    key: str
    value: str
    manifest: dict[str, str]
    sources: dict[str, str]
    producing_directory: str


class StageCompletion(TypedDict):
    stage: str
    status: str


class ReloadEvidence(TypedDict):
    original: Candidate
    before_flush: Candidate | None
    after_flush: Candidate | None
    import_returned: bool
    reloads: list[engine_types.PipelineReloaded]
    started: list[str]
    completions: list[StageCompletion]


class _CandidateContent(TypedDict):
    m: dict[str, str]
    s: dict[str, str]


def _helper_candidate(directory: pathlib.Path, stage_name: str) -> Candidate | None:
    with state.StateDB(directory, readonly=True) as db:
        entries = list(db.iter_prefix(b"sm:" + stage_name.encode() + b"\0"))
    assert len(entries) <= 1, entries
    if not entries:
        return None
    key, raw = entries[0]
    content = cast("_CandidateContent", json.loads(raw))
    return Candidate(
        key=key.hex(),
        value=raw.hex(),
        manifest=content["m"],
        sources=content["s"],
        producing_directory=str(directory),
    )


def _helper_completed_candidate(
    pipeline: PipelineLike, directory: pathlib.Path, storage: str
) -> Candidate:
    func = pipeline.get_stage("test/process")["func"]
    manifest = fingerprint.get_stage_fingerprint_cached("test/process", func)
    fingerprint.flush_and_close()
    candidate = _helper_candidate(directory, "test/process")
    assert candidate is not None, "the real fingerprint must generate a serialized candidate"
    assert candidate["manifest"] == manifest
    assert "pipeline.py" in candidate["sources"]
    assert "stage_helpers.py" in candidate["sources"]

    match storage:
        case "persisted":
            return candidate
        case "buffered":
            # Observe the encoder's real bytes, then force the identical public computation to
            # miss. The second candidate stays buffered; no private pending-write state is read.
            with state.StateDB(directory) as db:
                db.delete_raw_many([bytes.fromhex(candidate["key"])])
            metrics.enable()
            metrics.clear()
            assert fingerprint.get_stage_fingerprint_cached("test/process", func) == manifest
            assert metrics.summary()["fingerprint.manifest_cache.miss"]["count"] == 1
            assert _helper_candidate(directory, "test/process") is None
            return candidate
        case _:
            raise AssertionError(f"unknown candidate storage: {storage}")


class _ReloadSource:
    root: pathlib.Path
    pipeline_source: str
    config_source: str | None

    def __init__(
        self, root: pathlib.Path, pipeline_source: str, config_source: str | None = None
    ) -> None:
        self.root = root
        self.pipeline_source = pipeline_source
        self.config_source = config_source

    async def run(self, send: MemoryObjectSendStream[engine_types.InputEvent]) -> None:
        # There is no OS watcher in this driver: one public source delivers one complete edit.
        # Discovery, candidate production, reload rejection and stage execution remain real.
        (self.root / "stage_helpers.py").write_text(_REPLACEMENT_HELPER)
        (self.root / "pipeline.py").write_text(self.pipeline_source)
        paths = [str(self.root / "pipeline.py"), str(self.root / "stage_helpers.py")]
        if self.config_source is not None:
            config_path = self.root / ".pivot" / "config.yaml"
            config_path.write_text(self.config_source)
            paths.append(str(config_path))
        await send.send(
            engine_types.CodeOrConfigChanged(
                type="code_or_config_changed",
                paths=paths,
                data_paths=[],
            )
        )
        await anyio.sleep_forever()


class _ReloadEvents:
    reloads: list[engine_types.PipelineReloaded]
    started: list[str]
    completions: list[StageCompletion]
    reloaded: anyio.Event
    finished: anyio.Event

    def __init__(self) -> None:
        self.reloads = list[engine_types.PipelineReloaded]()
        self.started = list[str]()
        self.completions = list[StageCompletion]()
        self.reloaded = anyio.Event()
        self.finished = anyio.Event()

    async def handle(self, event: engine_types.OutputEvent) -> None:
        match event["type"]:
            case "pipeline_reloaded":
                self.reloads.append(event)
                self.reloaded.set()
            case "stage_started":
                self.started.append(event["stage"])
            case "stage_completed":
                self.completions.append(
                    StageCompletion(stage=event["stage"], status=event["status"])
                )
            case "engine_state_changed":
                if event["state"] == engine_types.EngineState.IDLE and self.completions:
                    self.finished.set()
            case _:
                return

    async def close(self) -> None:
        return


async def _helper_reload(
    root: pathlib.Path, pipeline: PipelineLike, mode: str, change: str
) -> _ReloadEvents:
    events = _ReloadEvents()
    targets: list[str] | None = None
    entered_read: int | None = None
    config_source: str | None = None
    match mode:
        case "cancelled" | "rejected":
            entered_read, entered_write = os.pipe()
            preamble = _RELINK + f"\nimport os\n\nos.write({entered_write}, b'1')\n"
            match mode:
                case "cancelled":
                    hold_read, _hold_write = os.pipe()
                    # Keep the writer open until process exit, never releasing the import to
                    # make cancellation succeed. Only the reload's daemon thread stays blocked.
                    preamble += (
                        f"os.read({hold_read}, 1)\npathlib.Path('import_returned').touch()\n"
                    )
                case "rejected":
                    preamble += "raise RuntimeError('rejected before replacement')\n"
            replacement = preamble + _PIPELINE
        case "successful":
            # Only the helper's body changes. The stage's function identity, hence its cache
            # key, stays the same while its manifest and execution result must change.
            replacement = _PIPELINE
        case "config-refused":
            config_source = "core:\n  state_dir: s2\n  max_workers: [\n"
            replacement = "import pathlib\n\npathlib.Path('import_started').touch()\n" + _PIPELINE
        case "pin":
            preamble = {"config": _CONFIG_EDIT, "symlink": _RELINK}[change]
            replacement = preamble + "\n" + _PIPELINE.replace("process", "fresh")
            # The old target disappears, so this successful reload fingerprints test/fresh
            # but starts no run that would reject the deliberately moved state directory.
            targets = ["test/process"]
        case _:
            raise AssertionError(f"unknown reload mode: {mode}")

    # This is the Engine/add_source/add_sink lifetime used by serve_test_support, without
    # an RPC listener: the test needs one code-change event, not a second transport to drive it.
    last_good_config = config_io.get_merged_config() if mode == "config-refused" else None
    last_good_resolution = state_dir.resolution_for(root) if mode == "config-refused" else None
    async with engine.Engine(pipeline=pipeline, targets=targets, max_workers=1) as eng:
        eng.add_source(_ReloadSource(root, replacement, config_source))
        eng.add_sink(events)
        with anyio.fail_after(60):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(functools.partial(eng.run, exit_on_completion=False))
                match mode:
                    case "cancelled":
                        assert entered_read is not None
                        await anyio.wait_readable(entered_read)
                        assert os.read(entered_read, 1) == b"1"
                        assert eng.is_reloading, "quit must overlap the blocked real import"
                        assert not events.reloads, "no replacement reload may finish before quit"
                    case "rejected" | "pin" | "config-refused":
                        await events.reloaded.wait()
                        await eng.wait_for_fingerprints()
                    case "successful":
                        await events.finished.wait()
                        await eng.wait_for_fingerprints()
                if mode == "config-refused":
                    assert config_io.get_merged_config() is last_good_config
                    assert state_dir.resolution_for(root) is last_good_resolution
                    # The config refusal must leave the Engine's actual loaded object alone.
                    assert eng._pipeline is pipeline
                tasks.cancel_scope.cancel()
    if entered_read is not None and mode == "rejected":
        assert os.read(entered_read, 1) == b"1"
    return events


async def _helper_main(root: pathlib.Path, mode: str, storage: str, change: str) -> None:
    os.chdir(root)
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "stage_helpers.py").write_text(_INITIAL_HELPER)
    with state_dir.entry_invocation():
        pipeline = discovery.discover_pipeline()
        assert pipeline is not None
        directory = state_dir.locate_state_dir(root)
        # This driver has no filesystem watcher to populate the registry's reload-diff baseline.
        _ = pipeline.ensure_fingerprint("test/process")
        original = _helper_completed_candidate(pipeline, directory, storage)
        events = await _helper_reload(root, pipeline, mode, change)
        stage_name = "test/fresh" if mode == "pin" else "test/process"
        before_flush = _helper_candidate(directory, stage_name)
        fingerprint.flush_and_close()
        after_flush = _helper_candidate(directory, stage_name)
        evidence = ReloadEvidence(
            original=original,
            before_flush=before_flush,
            after_flush=after_flush,
            import_returned=(root / "import_returned").exists(),
            reloads=events.reloads,
            started=events.started,
            completions=events.completions,
        )
        (root.parent / "manifest-evidence.json").write_text(json.dumps(evidence))


if __name__ == "__main__":
    anyio.run(_helper_main, pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
