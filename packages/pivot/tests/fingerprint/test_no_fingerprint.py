"""Integration tests for @no_fingerprint skip detection behavior."""

from __future__ import annotations

import functools
import importlib.util
import math
import os
import pathlib
import sys
from typing import TYPE_CHECKING

import pytest
from tests import helpers
from tests.fingerprint import source_races

from pivot import (
    code_files,
    compose,
    decorators,
    discovery,
    exceptions,
    executor,
    fingerprint,
    loaders,
    project,
    registry,
    stage_code,
    state_dir,
)
from pivot.storage import cache, disk, state
from pivot.storage import store as store_mod
from pivot.types import ArtifactIdentity, ArtifactRef, ArtifactTag

if TYPE_CHECKING:
    import multiprocessing as mp
    import types
    from collections.abc import Callable, Generator

    from pivot.executor import WorkerStageInfo
    from pivot.types import OutputMessage, StageResult


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


@decorators.no_fingerprint()
def _helper_no_fingerprint_stage() -> str:
    return "output"


def _helper_ast_fingerprint_stage() -> str:
    return str(math.pi)


# A `@no_fingerprint` stage hashes the file that defines it, which must be a file of the
# project, so a test with a temporary project root writes its stages there
# (`helpers.project_module`), never here.
_CODE_DEP_STAGES = """\
from pivot import compose, decorators


@decorators.no_fingerprint(code_deps=["helper.py"])
def with_code_dep() -> str:
    return "output"


@decorators.no_fingerprint(code_deps=["nonexistent.py"])
def missing_dep() -> str:
    return "output"


@compose.stage
@decorators.no_fingerprint(code_deps=["helper.py"])
def deps_inside_stage() -> str:
    return "output"


@decorators.no_fingerprint(code_deps=["helper.py"])
@compose.stage
def deps_outside_stage() -> str:
    return "output"
"""


def _output_ref(stage_name: str) -> ArtifactRef:
    return ArtifactRef(
        identity=ArtifactIdentity(stage_name, None),
        format=loaders.Text(),
        python_type=str,
        tag=ArtifactTag.DATA,
    )


def _make_stage_info(
    func: Callable[..., object],
    tmp_path: pathlib.Path,
    *,
    code_fingerprint: dict[str, str],
    outs: list[ArtifactRef],
    code_deps: tuple[str, ...] = (),
    no_fingerprint: bool = True,
) -> WorkerStageInfo:
    return {
        "func": func,
        "fingerprint": code_fingerprint,
        "deps": {},
        "signature": None,
        "outs": outs,
        "store_spec": {
            "cache_dir": str(tmp_path / ".pivot" / "cache"),
            "project_root": str(tmp_path),
            "pipeline_name": "test",
            "input_bindings": {},
            "checkout_modes": [
                cache.CheckoutMode.HARDLINK,
                cache.CheckoutMode.SYMLINK,
                cache.CheckoutMode.COPY,
            ],
        },
        "params": None,
        "variant": None,
        "overrides": {},
        "run_id": "test_run",
        "force": False,
        "no_commit": False,
        "params_arg_name": None,
        "project_root": tmp_path,
        "state_dir": tmp_path / ".pivot",
        "state_dir_resolution": tmp_path / ".pivot",
        "collection_params": {},
        "incremental_inputs": {},
        "unsafe_fingerprint": False,
        "no_fingerprint": no_fingerprint,
        "declared_code_files": (
            tuple(
                str(code_file.spelled.absolute())
                for code_file in code_files.code_files(
                    func, code_deps, project.get_project_root(), func.__name__, disk.DISK
                )
            )
            if no_fingerprint
            else ()
        ),
        "loaded_sources_token": "",
    }


def _apply_deferred_writes(
    stage_name: str,
    stage_info: WorkerStageInfo,
    result: StageResult,
) -> None:
    if "deferred_writes" not in result:
        return
    deferred = result["deferred_writes"]
    with state.StateDB(stage_info["state_dir"]) as state_db:
        state_db.apply_deferred_writes(stage_name, deferred)


def _read_output(stage_info: WorkerStageInfo, ref: ArtifactRef) -> str:
    store = store_mod.store_from_spec(stage_info["store_spec"])
    return store.checkout(ref).read_text()


def _file_entries(
    func: Callable[..., object], code_deps: list[str], stage_name: str
) -> dict[str, str]:
    """The ``file:`` entries a fingerprint computed on the disk gives a ``@no_fingerprint``
    stage's code files (``code_files.file_entries``)."""
    return code_files.file_entries(
        func, code_deps, project.get_project_root(), stage_name, disk.DISK, None
    ).entries


def _helper_edit_and_set_back(path: pathlib.Path, text: str) -> None:
    before = path.stat()
    path.write_text(text)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def _helper_write_again(path: pathlib.Path, text: str) -> None:
    path.write_text(text)


def _helper_edit_linked_and_set_back(path: pathlib.Path, text: str) -> None:
    """Edit in place a read-only file with a second link, and give it its mode back too."""
    path.chmod(0o644)
    _helper_edit_and_set_back(path, text)
    path.chmod(0o444)


@pytest.fixture
def repo_project_root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Make _REPO_ROOT, which holds this file, the project root, so the stages defined here are
    project files, and keep Pivot's state in tmp_path, never in the checkout.

    The fingerprint cache opens one readonly StateDB for the current project's state directory.
    With the checkout as the project root, that left packages/.pivot/state.lmdb in the source tree.
    Here the handle starts unopened, so it opens under tmp_path, and the test closes it; cache
    writes queued for another project stay out of this one (`fingerprint._current_pending_writes`).
    """

    def locate(_root: pathlib.Path) -> pathlib.Path:
        return tmp_path / ".pivot"

    monkeypatch.setattr("pivot.project._project_root_cache", _REPO_ROOT)
    monkeypatch.setattr(state_dir, "locate_state_dir", locate)
    monkeypatch.setattr(fingerprint, "_state_db", None)
    monkeypatch.setattr(fingerprint, "_state_db_dir", None)
    monkeypatch.setattr(
        fingerprint,
        "_pending_ast_writes",
        dict[pathlib.Path, list[fingerprint.AstHashEntry]](),
    )
    monkeypatch.setattr(
        fingerprint,
        "_pending_manifest_writes",
        dict[pathlib.Path, list[tuple[bytes, bytes]]](),
    )
    yield
    fingerprint._close_state_db()


@pytest.mark.usefixtures("repo_project_root")
def test_no_fingerprint_stage_skips_when_unchanged(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    fingerprint_map = _file_entries(_helper_no_fingerprint_stage, [], "no_fp")
    out = _output_ref("no_fp")
    stage_info = _make_stage_info(
        _helper_no_fingerprint_stage,
        tmp_path,
        code_fingerprint=fingerprint_map,
        outs=[out],
    )

    result1 = executor.execute_stage("no_fp", stage_info, worker_env, output_queue)
    assert result1["status"] == "ran", f"Expected ran, got: {result1}"
    _apply_deferred_writes("no_fp", stage_info, result1)

    result2, _ = helpers.settle_and_execute("no_fp", stage_info, worker_env, output_queue)
    assert result2["status"] == "cached", f"Expected skip, got: {result2}"


def test_no_fingerprint_reruns_on_source_file_change(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pivot.project._project_root_cache", tmp_path)

    stage_file = tmp_path / "stages.py"
    stage_file.write_text("def stage_func():\n    return 'v1'\n")

    spec = importlib.util.spec_from_file_location(
        "stages", stage_file, loader=discovery._ProjectSourceLoader("stages", str(stage_file))
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "stages", mod)
    spec.loader.exec_module(mod)
    decorators.no_fingerprint()(mod.stage_func)

    fp1 = _file_entries(mod.stage_func, [], "src_fp")
    assert any(k.startswith("file:") for k in fp1), "Fingerprint should include file: keys"

    out = _output_ref("src_fp")
    stage_info = _make_stage_info(mod.stage_func, tmp_path, code_fingerprint=fp1, outs=[out])

    result1 = executor.execute_stage("src_fp", stage_info, worker_env, output_queue)
    assert result1["status"] == "ran", f"Expected ran, got: {result1}"
    _apply_deferred_writes("src_fp", stage_info, result1)
    assert _read_output(stage_info, out) == "v1", "First run should write v1"

    # Different length from v1: a same-size rewrite within one second reuses the stale .pyc.
    stage_file.write_text("def stage_func():\n    return 'v2-changed'\n")
    spec2 = importlib.util.spec_from_file_location(
        "stages", stage_file, loader=discovery._ProjectSourceLoader("stages", str(stage_file))
    )
    assert spec2 is not None and spec2.loader is not None
    mod2 = importlib.util.module_from_spec(spec2)
    monkeypatch.setitem(sys.modules, "stages", mod2)
    spec2.loader.exec_module(mod2)
    decorators.no_fingerprint()(mod2.stage_func)

    fp2 = _file_entries(mod2.stage_func, [], "src_fp")
    assert fp1 != fp2, "Fingerprint should change when source file is modified"

    stage_info_changed = _make_stage_info(
        mod2.stage_func, tmp_path, code_fingerprint=fp2, outs=[out]
    )

    result2, _ = helpers.settle_and_execute("src_fp", stage_info_changed, worker_env, output_queue)
    assert result2["status"] == "ran", f"Expected re-run, got: {result2}"
    assert result2["reason"] == "Code changed", "Expected Code changed reason"
    assert _read_output(stage_info_changed, out) == "v2-changed", "Re-run should write v2"


def test_no_fingerprint_reruns_on_code_deps_change(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pivot.project._project_root_cache", tmp_path)
    (tmp_path / "helper.py").write_text("value = 1\n")

    stage_func = helpers.project_module(tmp_path, _CODE_DEP_STAGES).with_code_dep
    fingerprint_map = _file_entries(stage_func, ["helper.py"], "no_fp_dep")
    assert "file:helper.py" in fingerprint_map, "Fingerprint should include helper.py"

    out = _output_ref("no_fp_dep")
    stage_info = _make_stage_info(
        stage_func,
        tmp_path,
        code_fingerprint=fingerprint_map,
        outs=[out],
        code_deps=("helper.py",),
    )

    result1 = executor.execute_stage("no_fp_dep", stage_info, worker_env, output_queue)
    assert result1["status"] == "ran", f"Expected ran, got: {result1}"
    _apply_deferred_writes("no_fp_dep", stage_info, result1)

    (tmp_path / "helper.py").write_text("value = 2\n")
    fingerprint_changed = _file_entries(stage_func, ["helper.py"], "no_fp_dep")
    stage_info_changed = _make_stage_info(
        stage_func,
        tmp_path,
        code_fingerprint=fingerprint_changed,
        outs=[out],
        code_deps=("helper.py",),
    )

    result2, _ = helpers.settle_and_execute(
        "no_fp_dep", stage_info_changed, worker_env, output_queue
    )
    assert result2["status"] == "ran", f"Expected re-run, got: {result2}"
    assert result2["reason"] == "Code changed", "Expected Code changed reason"


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(_helper_edit_and_set_back, id="modification-time-set-back"),
        pytest.param(_helper_edit_linked_and_set_back, id="linked-and-set-back"),
        pytest.param(_helper_write_again, id="within-one-clock-step"),
    ],
)
def test_a_code_file_edited_since_its_hash_is_read_again_in_one_session(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: Callable[[pathlib.Path, str], None],
) -> None:
    """A watch or a server keeps the hash of each declared code file between its runs: it stands
    only while no write has reached the file."""
    monkeypatch.setattr("pivot.project._project_root_cache", tmp_path)
    stage_func = helpers.project_module(tmp_path, _CODE_DEP_STAGES).with_code_dep
    helper = tmp_path / "helper.py"
    stale = list[int]()
    for number in range(20):
        helper.unlink(missing_ok=True)
        helper.write_text(f"value = {number:02}\n")
        if edit is _helper_edit_linked_and_set_back:
            os.link(helper, tmp_path / f"{number}.second")
            helper.chmod(0o444)
        first = code_files.file_entries(
            stage_func, ["helper.py"], tmp_path, "stage", disk.DISK, None
        )
        edit(helper, f"value = {number + 50:02}\n")
        again = code_files.file_entries(
            stage_func,
            ["helper.py"],
            tmp_path,
            "stage",
            disk.DISK,
            code_files.Cached(first.entries, first.hashed),
        )
        if again.entries["file:helper.py"] != cache.hash_file(helper)[0]:
            stale.append(number)
    assert stale == [], "the hash of the bytes before the edit"


@pytest.mark.usefixtures("repo_project_root")
def test_no_fingerprint_skip_unrelated_change(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    fingerprint_map = _file_entries(_helper_no_fingerprint_stage, [], "no_fp")

    out = _output_ref("no_fp")
    stage_info = _make_stage_info(
        _helper_no_fingerprint_stage,
        tmp_path,
        code_fingerprint=fingerprint_map,
        outs=[out],
    )

    result1 = executor.execute_stage("no_fp", stage_info, worker_env, output_queue)
    assert result1["status"] == "ran", f"Expected ran, got: {result1}"
    _apply_deferred_writes("no_fp", stage_info, result1)

    (tmp_path / "unrelated.txt").write_text("unrelated")
    result2, _ = helpers.settle_and_execute("no_fp", stage_info, worker_env, output_queue)
    assert result2["status"] == "cached", f"Expected skip, got: {result2}"


@pytest.mark.usefixtures("repo_project_root")
def test_no_fingerprint_mixed_pipeline(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    ast_fingerprint = fingerprint.get_stage_fingerprint_cached(
        "ast_stage", _helper_ast_fingerprint_stage
    )
    no_fp_fingerprint = _file_entries(_helper_no_fingerprint_stage, [], "no_fp")

    ast_out = _output_ref("ast_stage")
    no_fp_out = _output_ref("no_fp")

    ast_info = _make_stage_info(
        _helper_ast_fingerprint_stage,
        tmp_path,
        code_fingerprint=ast_fingerprint,
        outs=[ast_out],
        no_fingerprint=False,
    )
    no_fp_info = _make_stage_info(
        _helper_no_fingerprint_stage,
        tmp_path,
        code_fingerprint=no_fp_fingerprint,
        outs=[no_fp_out],
    )

    result1_ast = executor.execute_stage("ast_stage", ast_info, worker_env, output_queue)
    assert result1_ast["status"] == "ran", f"Expected ran, got: {result1_ast}"
    _apply_deferred_writes("ast_stage", ast_info, result1_ast)

    result1_no_fp = executor.execute_stage("no_fp", no_fp_info, worker_env, output_queue)
    assert result1_no_fp["status"] == "ran", f"Expected ran, got: {result1_no_fp}"
    _apply_deferred_writes("no_fp", no_fp_info, result1_no_fp)

    result2_ast, _ = helpers.settle_and_execute("ast_stage", ast_info, worker_env, output_queue)
    assert result2_ast["status"] == "cached", f"Expected skip, got: {result2_ast}"

    result2_no_fp, _ = helpers.settle_and_execute("no_fp", no_fp_info, worker_env, output_queue)
    assert result2_no_fp["status"] == "cached", f"Expected skip, got: {result2_no_fp}"


def test_no_fingerprint_missing_code_deps_file(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pivot.project._project_root_cache", tmp_path)
    stage_func = helpers.project_module(tmp_path, _CODE_DEP_STAGES).missing_dep
    with pytest.raises(FileNotFoundError, match="nonexistent.py"):
        _file_entries(stage_func, ["nonexistent.py"], "missing_dep")


@pytest.mark.parametrize(
    "stage_name",
    [
        pytest.param("deps_inside_stage", id="no_fingerprint-inside-stage"),
        pytest.param("deps_outside_stage", id="no_fingerprint-outside-stage"),
    ],
)
def test_no_fingerprint_code_deps_tracked_through_pipeline(
    stage_name: str, set_project_root: pathlib.Path
) -> None:
    (set_project_root / "helper.py").write_text("value = 1\n")
    stage_func = getattr(helpers.project_module(set_project_root, _CODE_DEP_STAGES), stage_name)
    pipeline = compose.Pipeline("test", root=set_project_root)
    with pipeline:
        stage_func()

    fp = pipeline.ensure_fingerprint(f"test/{stage_name}")

    assert any(k.startswith("file:") for k in fp), f"Expected file-hash fingerprint, got: {fp}"
    assert "file:helper.py" in fp, f"code_deps file must be part of the fingerprint, got: {fp}"


class _FingerprintCalls:
    """Count real stage-fingerprint computations without replacing any call or result."""

    def __init__(self) -> None:
        self.calls: int = 0

    def __call__(self, frame: types.FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is registry._compute_stage_fingerprint.__code__:
            self.calls += 1


def test_a_missing_code_file_is_fingerprinted_once_on_the_disk(
    set_project_root: pathlib.Path,
) -> None:
    """A run's stage-code read fails on its missing code file after one fingerprint attempt:
    its disk view cannot repair a failure of the fingerprint already computed from that disk."""
    root = set_project_root
    stages = helpers.project_module(root, _CODE_DEP_STAGES)
    with compose.Pipeline("test", root=root) as pipeline:
        compose.stage(stages.missing_dep)()
    info = pipeline.get_stage("test/missing_dep")
    counted = _FingerprintCalls()

    with pytest.raises(
        exceptions.PivotError,
        match="^Stage 'test/missing_dep': fingerprinting failed: code file not found: nonexistent.py$",
    ):
        source_races._profiled(
            counted,
            functools.partial(stage_code.stage_code, pipeline, info, root, foresee=None),
        )

    assert counted.calls == 1


@pytest.mark.parametrize("retargeted", [False, True], ids=["unchanged", "retargeted"])
def test_a_session_reuses_the_disk_fingerprint_after_a_code_file_moves(
    set_project_root: pathlib.Path, retargeted: bool
) -> None:
    """A session has cached its stage's fingerprint before a link is retargeted. Its first
    disk decision fingerprints the file now reached once, then later decisions reuse that
    fingerprint. The control: an unchanged link needs no new computation."""
    root = set_project_root
    first = root / "first.txt"
    first.write_text("first\n")
    second = root / "second.txt"
    second.write_text("second\n")
    link = root / "helper.py"
    link.symlink_to(first.name)
    stages = helpers.project_module(root, _CODE_DEP_STAGES)
    with compose.Pipeline("test", root=root) as pipeline:
        stages.deps_inside_stage()
    name = "test/deps_inside_stage"
    before = dict(pipeline.ensure_fingerprint(name))
    if retargeted:
        link.unlink()
        link.symlink_to(second.name)
    info = pipeline.get_stage(name)
    counted = _FingerprintCalls()
    read_code = functools.partial(stage_code.stage_code, pipeline, info, root, foresee=None)

    current = source_races._profiled(counted, read_code)
    again = source_races._profiled(counted, read_code)

    assert counted.calls == int(retargeted)
    assert current.manifest is again.manifest
    assert pipeline.ensure_fingerprint(name) is current.manifest
    assert (current.manifest == before) is not retargeted
