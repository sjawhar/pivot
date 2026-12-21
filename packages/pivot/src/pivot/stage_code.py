"""A stage's code as its decision takes it: the fingerprint (``stage_code``), with the marks of the
user modules it uses that changed after pivot loaded them (``source_marked_fingerprint``), and the
stage prepared from it under the fingerprinting lock (``prepare_held``), as the run's settle, the
prediction walk and ``pivot commit`` take it."""

from __future__ import annotations

import functools
import inspect
import pathlib
from typing import TYPE_CHECKING, Any, NamedTuple

from pivot import (
    code_files,
    exceptions,
    fingerprint,
    inline_settle,
    loaded_source,
    registry,
    skip,
    types,
)
from pivot import state_dir as state_dir_mod
from pivot.storage import lock

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Mapping

    from pivot import parameters, source_provenance


class StageCode(NamedTuple):
    """A stage's fingerprint as the one fingerprint function gives it (``stage_code``): what its
    decision compares, and what the worker that runs it is sent."""

    manifest: dict[str, str]
    """The stage's fingerprint (``_fingerprint``), as ``worker.WorkerStageInfo.fingerprint`` sends
    it."""
    effective: dict[str, str]
    """``manifest`` with the marks of the user modules it uses that changed after pivot loaded
    them or whose source pivot cannot read (``source_marked_fingerprint``)."""
    sources_token: str
    """The token of the loaded-source records the stage carries (``loaded_source.stage_records``)."""
    sources: dict[str, str] | None
    """Those records, where the worker's own token is another."""
    declared_code_files: tuple[str, ...]
    """A ``@no_fingerprint`` stage's declared code files, as spelled; none for any other."""
    unsafe_fingerprint: bool
    """Whether unsafe fingerprinting let a refusal of this fingerprint pass, as
    ``worker.WorkerStageInfo.unsafe_fingerprint`` sends it."""
    read_submodules: tuple[str, ...]
    """The submodules the stage reads through their packages, which the coordinator sends with it
    (``executor.core.add_sent_submodules``)."""


def stage_code(
    pipeline: registry.PipelineLike,
    info: registry.RegistryStageInfo,
    project_root: pathlib.Path,
    *,
    foresee: lock.ForeseenStores | None,
) -> StageCode:
    """The fingerprint of the stage ``info`` registers (``_fingerprint``), from ``pipeline`` and
    the loaded-source records of its load: the one function the run's settle, the prediction walk
    and ``pivot commit`` take a stage's code from. What the fingerprint sets beside the manifest
    (``unsafe_fingerprint``, ``read_submodules``) is read at once, so the worker gets what this
    fingerprint set, whatever a later one sets there. The source check finds the stage's module
    through ``foresee``'s view (``source_marked_fingerprint``); module lookups read its model of
    downloaded archives. None means the disk."""

    fingerprinted = _fingerprint(pipeline, info, project_root, foresee)
    manifest = fingerprinted.manifest
    declared = code_files.declared_files(info, project_root)
    token, sources = loaded_source.stage_records(manifest, fingerprinted.records)
    effective = source_marked_fingerprint(
        manifest,
        func=info["func"],
        outs=info["outs"],
        no_fingerprint=info["no_fingerprint"],
        declared_code_files=declared,
        project_root=project_root,
        view=lock.view_of(foresee),
        sources_token=token,
        sources=sources,
    )
    return StageCode(
        manifest,
        effective,
        token,
        sources,
        declared,
        fingerprinted.unsafe,
        fingerprinted.read_submodules,
    )


class _Fingerprint(NamedTuple):
    """A stage's fingerprint as ``stage_code`` takes it (``_fingerprint``)."""

    manifest: dict[str, str]
    unsafe: bool
    read_submodules: tuple[str, ...]
    # The loaded-source records it was computed from (``fingerprint.SourceEvidence.records``)
    records: Mapping[str, source_provenance.SourceWitness] | None


def _fingerprint(
    pipeline: registry.PipelineLike,
    info: registry.RegistryStageInfo,
    project_root: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> _Fingerprint:
    """The fingerprint of the stage ``info`` registers: the registry's, the disk's
    (``ensure_fingerprint``), where it holds each code file's entry that a fingerprint computed
    now gives through ``view`` (``code_files.current``, which raises that fingerprint's error for
    a code file missing there) and each other workspace read it made gives its answer through
    ``view`` too (``fingerprint.SourceEvidence.holds_through``: a code file's resolution, a module
    located by name, a source file's bytes). Else that fingerprint, computed now and kept in no
    cache (``registry.fingerprint_through``): where the run's earlier writes lead a code file to
    another file, restore one or a module a stage imports, or remove a link a function's file is
    reached by; and where the disk's fingerprint fails, as the run's need not: the restore writes
    a file the disk lacks, or the run fails first on a code file its start removes (for a stage
    that is not ``@no_fingerprint``, where a workspace read the failed fingerprint made answers
    otherwise through ``view``). A watch or serve session's run, whose start cached the
    fingerprint before those writes, takes the one a one-shot run computes at the stage's turn:
    ``ensure_fingerprint`` computes it again where a read it made answers otherwise, or, where
    its worker-import check took a confirming interpreter's report, after any write of the run."""
    view = lock.view_of(foresee)
    if foresee is None:
        cached = pipeline.ensure_fingerprint(info["name"])
        if code_files.current(info, project_root, view, _cached(info, cached)):
            return _registered(info, cached)
        return _computed(*registry.refresh_fingerprint(pipeline.get_stage(info["name"])))
    with fingerprint.failed_attempt_located() as failed:
        try:
            cached = pipeline.ensure_fingerprint(info["name"])
        except exceptions.PivotError:
            if not info["no_fingerprint"] and fingerprint.located_hold(failed, foresee):
                raise
        else:
            if code_files.current(info, project_root, view, _cached(info, cached)) and (
                "source_evidence" not in info or info["source_evidence"].holds_through(foresee)
            ):
                return _registered(info, cached)
    return _computed(*registry.fingerprint_through(info, foresee))


def _cached(info: registry.RegistryStageInfo, cached: dict[str, str]) -> code_files.Cached:
    """The registry's fingerprint `cached` of the stage `info` registers, with the hashes of its
    code files the registry keeps beside it: read once `ensure_fingerprint` returned, which
    writes them on `info` when it computes the fingerprint, so that a stage's first fingerprint
    does not hash its code files a second time."""
    hashed = info["hashed_code_files"] if "hashed_code_files" in info else {}
    return code_files.Cached(cached, hashed)


def _registered(info: registry.RegistryStageInfo, cached: dict[str, str]) -> _Fingerprint:
    """The registry's fingerprint ``cached`` of the stage ``info`` registers, with what the
    registry keeps beside it."""
    return _Fingerprint(
        cached,
        info["unsafe_fingerprint"],
        info["read_submodules"] if "read_submodules" in info else (),
        info["source_evidence"].records if "source_evidence" in info else None,
    )


def _computed(
    computed: registry.ComputedFingerprint, evidence: fingerprint.SourceEvidence
) -> _Fingerprint:
    """A fingerprint computed now, with the source evidence it was computed from."""
    return _Fingerprint(
        computed.manifest, computed.unsafe, computed.read_submodules, evidence.records
    )


def used_modules(
    func: Callable[..., Any],
    no_fingerprint: bool,
    declared_code_files: tuple[str, ...],
    manifest: dict[str, str],
    project_root: pathlib.Path,
    view: state_dir_mod.View,
) -> tuple[dict[str, str], set[str]]:
    """The entries of ``manifest`` a source check reads, and the user modules the stage's code
    is: a ``@no_fingerprint`` stage's declared files (its loaders' entries kept, the files that
    no run read marked unreadable), else the module that defines ``func`` when pivot holds a
    record of it or its file, resolved through ``view`` (``View.resolve``: a prediction's, as
    the run's writes before the stage leave the workspace; the disk for the run), lies in
    ``project_root``."""
    if no_fingerprint:
        files = set(declared_code_files)
        # The body contributes only file hashes; code and owner entries belong to loaders.
        # check_stage uses manifest_entries to parse their dependency/output prefixes.
        loaders = {
            key: value
            for key, value in manifest.items()
            if key.startswith(("dep:", "out:", "owner:"))
        }
        resolve = state_dir_mod.resolver(view)
        skip.mark_unreadable_source(
            loaders, loaded_source.modules_without_one_run(files, resolve=resolve)
        )
        return loaders, loaded_source.modules_from_files(files, resolve=resolve)
    used = set[str]()
    stage_func = inspect.unwrap(func)
    if loaded_source.coordinator_record(stage_func.__module__) is not None:
        used.add(stage_func.__module__)
        return manifest, used
    stage_file = inspect.getsourcefile(stage_func)
    if (
        isinstance(stage_file, str)
        and fingerprint.relative_text(
            str(view.resolve(pathlib.Path(stage_file))), str(project_root)
        )
        is not None
    ):
        used.add(stage_func.__module__)
    return manifest, used


def source_marked_fingerprint(  # noqa: PLR0913 - the parts of a stage its source check reads
    manifest: dict[str, str],
    *,
    func: Callable[..., Any],
    outs: list[types.ArtifactRef],
    no_fingerprint: bool,
    declared_code_files: tuple[str, ...],
    project_root: pathlib.Path,
    view: state_dir_mod.View,
    sources_token: str,
    sources: dict[str, str] | None,
) -> dict[str, str]:
    """``manifest`` with the marks of the user modules the stage uses that changed after pivot
    loaded them or whose source pivot cannot read (``loaded_source.check_stage`` against the
    loaded-source records ``sources_token`` and ``sources``); ``manifest`` itself when none
    does. The stage's own module is found through ``view`` (``used_modules``)."""
    outputs = {types.identity_key(out.identity) for out in outs}
    checked_manifest, used = used_modules(
        func, no_fingerprint, declared_code_files, manifest, project_root, view
    )
    edited, unreadable = loaded_source.check_stage(
        checked_manifest, outputs, used, sources_token, sources
    )
    if not edited and not unreadable:
        return manifest
    effective = dict(manifest)
    if edited:
        skip.mark_edited_source(effective, edited)
    if unreadable:
        skip.mark_unreadable_source(effective, unreadable)
    return effective


class Prepared(NamedTuple):
    """A stage as its step decides it (``prepare``)."""

    stage: skip.DecisionStage
    code: StageCode


def prepare(
    pipeline: registry.PipelineLike,
    info: registry.RegistryStageInfo,
    *,
    overrides: parameters.ParamsOverrides | None,
    project_root: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> Prepared:
    """The stage ``info`` registers, built from that registry entry, its code (``stage_code``,
    reading through ``foresee``) and ``overrides``, decided on that code's
    fingerprint and unsafe flag, the ones its worker gets: on the uncached path
    (``registry.fingerprint_through``) they are not the entry's."""
    code = stage_code(pipeline, info, project_root, foresee=foresee)
    stage = skip.DecisionStage.of(
        info,
        fingerprint=code.effective,
        unsafe_fingerprint=code.unsafe_fingerprint,
        overrides=overrides,
    )
    return Prepared(stage, code)


_FINGERPRINTING_POLL_SECONDS = 0.1
"""How often a step waiting for the fingerprinting lock looks at its run's stop flag."""


def prepare_held(  # noqa: PLR0913 - the lock and the stop flag beside the stage's
    fingerprinting: threading.Lock | None,
    pipeline: registry.PipelineLike,
    info: registry.RegistryStageInfo,
    *,
    overrides: parameters.ParamsOverrides | None,
    project_root: pathlib.Path,
    foresee: lock.ForeseenStores | None,
    stop: threading.Event | None = None,
) -> Prepared:
    """``prepare``, holding ``fingerprinting`` where given (``engine.Engine.fingerprinting``): how
    the run's settle, the prediction walk and ``pivot commit`` prepare a stage, the walk's
    through its view and its model of the cache its downloads leave, the others' through the
    disk (``foresee`` is None). With ``stop``, the run's, a wait for the lock ends with
    ``exceptions.RunStopped`` once it is set, as a settle's waits for an artifact lock and the
    naming lock end; a free lock is taken while it is set. A settle on the event loop's thread
    takes only a free lock, and starts again on a worker thread where another holds it
    (``inline_settle.refuse_wait``)."""
    held = functools.partial(
        prepare,
        pipeline,
        info,
        overrides=overrides,
        project_root=project_root,
        foresee=foresee,
    )
    if fingerprinting is None:
        return held()
    if not fingerprinting.acquire(blocking=False):
        inline_settle.refuse_wait(
            f"the fingerprinting lock, which another stage holds, to fingerprint {info['name']}"
        )
        if stop is None:
            fingerprinting.acquire()
        else:
            while not fingerprinting.acquire(timeout=_FINGERPRINTING_POLL_SECONDS):
                if stop.is_set():
                    raise exceptions.RunStopped(
                        f"stopped while waiting to fingerprint stage {info['name']}"
                    )
    try:
        return held()
    finally:
        fingerprinting.release()
