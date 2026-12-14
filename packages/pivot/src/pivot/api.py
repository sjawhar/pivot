"""Pivot's stable programmatic interface, for code that drives Pivot from outside it.

Pipelines are written with the names ``pivot`` exports (``Pipeline``, ``stage``, ``StageParams``,
...). This module adds what a program needs to run Pivot's command line with hooks, read what a
lock records, or ask how Pivot reads a module. These two are Pivot's stable surface: a change
to either that breaks a caller is released as a breaking change (a ``feat!`` commit) whose
release notes name it. A public name of any other module of the package carries no such
promise, and a private name (one that starts with ``_``) none at all.

What it gives:

- ``main`` runs the command line with ``Hooks``: code run around each pipeline load, after
  each load, and before each ``repro`` or ``run`` starts, which can refuse targets.
- ``project_scope`` and ``cache_files_dir`` read another project, and where it keeps its cache
  objects.
- ``stage_fingerprint`` is a stage's code manifest as a run computes it and a lock records it.
- ``stage_decisions`` predicts reuse, restores and runs, with run keys and waiting producers.
- ``manifest_value`` is the value one key of that manifest records for the object it names,
  for a lock whose stage no walk reaches (a stage renamed or gone, or another checkout's).
  Pivot is to narrow module constants and defaults to scalars; then what it returns for a
  ``const:`` or ``default:`` key holding a tuple, a frozenset or a compiled regex changes, as a
  ``feat!`` to this module.
- ``distribution_key_values`` is the value of a ``dist:`` key. It is apart from
  ``manifest_value`` because no object gives it: it hashes the files of an install found on
  ``sys.path``, and a caller needs each install's answer (none, one, several, or one Pivot gives
  no key), which one value cannot carry.
- ``handle_pipeline``, ``is_user_module`` and ``find_module_spec`` answer what Pivot knows of a
  handle and of a module.
"""

from __future__ import annotations

import functools
import sys
from typing import TYPE_CHECKING, Any, cast

from pivot import fingerprint, installed_distributions, registry, types
from pivot import hooks as hooks_mod
from pivot.config import io as config_io
from pivot.config import models as config_models

if TYPE_CHECKING:
    import contextlib
    import importlib.machinery
    import pathlib
    from collections.abc import Collection

    from pivot import compose

__all__ = [
    "ComputedFingerprint",
    "Hooks",
    "PipelineLike",
    "RegistryStageInfo",
    "RunPlan",
    "RunRequest",
    "StageDecision",
    "cache_files_dir",
    "distribution_key_values",
    "find_module_spec",
    "handle_pipeline",
    "is_user_module",
    "main",
    "manifest_value",
    "project_scope",
    "stage_decisions",
    "stage_fingerprint",
]

Hooks = hooks_mod.Hooks
RunRequest = hooks_mod.RunRequest
RunPlan = hooks_mod.RunPlan
ComputedFingerprint = registry.ComputedFingerprint
RegistryStageInfo = registry.RegistryStageInfo
PipelineLike = registry.PipelineLike
StageDecision = types.StageDecision


def main(hooks: Hooks | None = None) -> None:
    """Run Pivot's command line on ``sys.argv`` in this process, as ``pivot.cli.main`` does, with
    ``hooks`` set for that command alone. It ends as the command does, by ``SystemExit``.

    - ``around_load()``: each pipeline discovery runs inside the context it returns; the context
      must not suppress the load's exceptions. A ``pipeline.py`` that ``repro`` names as a
      target is loaded outside it.
    - ``after_load(pipeline)``: each pipeline a command stores for its own use, before it reads an
      input of it; a watch session's reloads are not stored so.
    - ``before_run(request)``: each ``repro`` and ``run`` command, once, before its first run
      (``RunRequest``); it returns what to run (``RunPlan``). Pivot prints each refused target on
      stderr as ``<target>: refused: <why>``, counts it failed in the run's summary and its
      ``--jsonl`` events, and exits 1; its ``stage_complete`` event carries a ``timestamp`` in
      place of the run's ``index`` and ``total`` (``docs/architecture/watch.md``). A plan that
      would still run a refused target (kept and refused, refused beside the whole pipeline, or
      a dependency of a kept target, an instance of a mapped stage the run expands included)
      or adds a target the command did not name is an error. A plan's empty target list runs
      nothing, also when the request's own list is empty: ``repro <dir>/pipeline.py`` whose
      pipeline registers no stage of its own asks with ``targets: []``, so a hook that passes
      the request's targets through unchanged runs nothing there, where the command without a
      hook runs the whole project. ``--dry-run`` and ``--explain`` start no run and ask no
      hook; a watch session asks it for its first run only, and neither its later runs nor
      runs a client requests over its RPC socket count a refusal, so such a session ends as it
      would without one; a TUI quit early exits as it quits.

    Pivot's workers start by importing the main module, so a script calls this under
    ``if __name__ == "__main__":``, with its hooks defined at module level.
    """
    from pivot import cli

    with hooks_mod.installed(hooks or Hooks()):
        cli.main()


def project_scope(root: pathlib.Path) -> contextlib.AbstractContextManager[None]:
    """Read the project at ``root`` inside the block: its root and its merged configuration,
    whatever this process read before. Both come back when the block ends, however it ends."""
    return config_io.project_bound(root)


def cache_files_dir() -> pathlib.Path:
    """The directory of the current project's cache objects: ``files`` of the cache that
    ``PIVOT_CACHE_DIR``, the ``cache.dir`` configuration or the state directory gives."""
    return config_io.locate_cache_dir() / "files"


def stage_fingerprint(
    stage_name: str, info: registry.RegistryStageInfo, *, use_manifest_cache: bool = True
) -> ComputedFingerprint:
    """The fingerprint of the stage ``stage_name`` whose registry entry is ``info`` (a loaded
    pipeline's ``get_stage(name)``, or a mapped stage's template's ``get_template(name)["info"]``):
    its manifest as a lock records it, whether unsafe fingerprinting downgraded a refusal, and
    the submodules it reads through library packages. As a run computes it, the manifest cache
    included; ``use_manifest_cache=False`` walks the stage's code even where that cache holds it.
    Raises ``pivot.exceptions.PivotError`` naming the stage when Pivot refuses to fingerprint it.
    """
    computed, _evidence = _fingerprint_with_evidence(
        stage_name, info, use_manifest_cache=use_manifest_cache
    )
    return computed


def _fingerprint_with_evidence(
    stage_name: str, info: registry.RegistryStageInfo, *, use_manifest_cache: bool = True
) -> tuple[ComputedFingerprint, fingerprint.SourceEvidence]:
    """``stage_fingerprint``, with the source evidence the fingerprint was computed from."""
    return fingerprint.until_current(
        functools.partial(
            registry._compute_fingerprint,  # pyright: ignore[reportPrivateUsage] - the API is the registry's public entry
            stage_name,
            info,
            use_manifest_cache=use_manifest_cache,
        )
    )


def stage_decisions(
    pipeline: PipelineLike,
    targets: list[str] | None = None,
    *,
    single_stage: bool = False,
    force: bool = False,
    remote_run_cache: bool | None = None,
) -> list[StageDecision]:
    """Predict each stage in execution order without running or restoring it.

    ``skip`` means its lock and workspace outputs match; ``restore`` restores outputs from the
    cache under a matching lock; ``run_cache`` restores a matching local or remote row. ``run``
    executes code, ``cannot_run`` names a refusal, and ``waits`` needs its direct producers first.
    The list includes instances and mapped stages not yet expanded, but no orphaned instance.
    Each row has ``stage``, ``outcome``, ``source``, ``reason``, ``run_key`` and ``waits_on``.
    A run key is the 64-hex key when inputs are known, otherwise None. ``waits_on`` names only
    direct producers whose decision is run, waits or cannot_run; other outcomes have no waits.

    ``single_stage`` predicts ``pivot run <targets>`` from workspace input bytes, in the run's
    order (each target after the targets it reads from, else as given), waiting only on a
    selected target. With ``targets=None`` it decides every stage alone, as commit does. It
    reads no remote row. Otherwise ``remote_run_cache=None`` reads ``remote.run_cache``.

    Raises ``PipelineConfigError`` if a fingerprinted source file changed, disappeared or cannot
    be read on disk, or the state directory moved since load; ``StageNotFoundError`` for unknown
    targets; ``RemoteError`` for an unusable requested remote; ``ValidationError`` when a stage
    requests more of a resource than its capacity, as the run refuses it before any stage; and
    ``ValueError`` for ``single_stage=True, remote_run_cache=True``. Mapped targets refuse
    single-stage mode.
    A value reassigned in the caller's own process, with no source file changed, is not followed.
    A caller that changes code must load the pipeline again; this function never reloads it.
    """
    from pivot import compose, discovery, exceptions, expansion, loaded_source, names, status
    from pivot import state_dir as state_dir_mod
    from pivot.remote import run_cache

    if single_stage and remote_run_cache:
        raise ValueError(
            "pivot run reads no remote run-cache row: remote_run_cache=True cannot be given "
            + "with single_stage=True"
        )
    with (
        config_io.project_bound(pipeline.root),
        state_dir_mod.entry_invocation(pipeline.resolved_state_dirs),
    ):
        discovery.require_current_state_dirs(pipeline)
        current_sources = loaded_source.user_sources()
        if isinstance(pipeline, compose.Pipeline):
            if pipeline.user_sources is None:
                pipeline.remember_user_sources(current_sources)
            remembered = pipeline.user_sources
            assert remembered is not None
            files = set(pipeline.source_files)
        else:
            remembered = current_sources
            files = set[tuple[str, str]]()
        stages = pipeline.list_stages()
        templates = pipeline.list_templates()
        available = dict.fromkeys([*stages, *templates])
        resolved = None if targets is None else list[str]()
        if resolved is not None:
            for target in targets or ():
                name = names.resolve_stage_name(target, available)
                template = registry.template_of(name, templates)
                if name not in available and template is None:
                    matches = [
                        t
                        for t in templates
                        if registry.template_of(target, [t.rsplit("/", 1)[-1]]) is not None
                    ]
                    if len(matches) == 1:
                        template = matches[0]
                        name = template + target[len(template.rsplit("/", 1)[-1]) :]
                    else:
                        raise exceptions.StageNotFoundError(
                            [target], available_stages=list(available)
                        )
                if single_stage and (name in templates or template is not None):
                    raise expansion.single_stage_refusal(
                        name, pipeline.get_template(name if name in templates else template or "")
                    )
                resolved.append(name)
        remote = None if single_stage else run_cache.configured_remote(remote_run_cache)
        decisions = status.stage_decisions(
            pipeline, resolved, single_stage=single_stage, force=force, remote=remote
        )
        current_sources = loaded_source.user_sources()
        known = set(remembered) | set(current_sources)
        for decision in decisions:
            name = decision["stage"]
            if name in templates:
                info = pipeline.get_template(name)["info"]
                computed, evidence = _fingerprint_with_evidence(name, info)
                manifest = computed.manifest
            else:
                info = pipeline.get_stage(name)
                manifest = pipeline.ensure_fingerprint(name)
                evidence = info["source_evidence"] if "source_evidence" in info else None
            for module in loaded_source.manifest_modules(
                manifest, [types.identity_key(out.identity) for out in info["outs"]], known
            ):
                source = remembered.get(module, current_sources.get(module))
                if source is not None:
                    files.add(source)
            if evidence is not None:
                # The bytes each code record the fingerprint used was compiled from: the stage's
                # own function among them, which its manifest names by no module (`self:<name>`).
                # Two baselines for one file both stay: the disk can match at most one of them.
                files.update(
                    (witness.loaded.filename, witness.loaded.digest)
                    for witness in evidence.records.values()
                    if witness.loaded.digest is not None
                )
                files.update(
                    (filename, digest) for filename, digest in evidence.files.items() if digest
                )
        discovery.require_source_files_on_disk(pipeline, files)
        return decisions


def manifest_value(key: str, obj: Any) -> str | None:
    """The value a lock written now would record under code-manifest key ``key``, computed from
    ``obj`` in this process, without walking a stage. ``obj`` is what the key's reference names:

    - ``func:``, ``class:``: the function or class; its code hash. A decorated function's
      wrapper will do: the hash is the wrapped function's, which is what the walk records,
      unless the key is the wrapper's own (``<binding>.<wrapper>``). A property or a
      cached_property is its getter's hash, and the descriptor itself may be passed.
    - ``dep:``/``out:`` ``<name>:loader:<class>:<load|save|empty>``: the loader method; its
      hash. A loader's other keys under ``dep:<name>:`` or ``out:<key>:`` are not read (a
      dependency's or an output's name may itself be a kind, so the key does not say where the
      inner key starts): they raise ``ValueError``.
    - ``schema:``: the pydantic model; its schema hash.
    - ``const:``: the constant's value: a scalar's repr, the form of a tuple or frozenset of
      scalars or of a compiled regex, or a user Enum member's class, name and value.
    - ``ext:``: the library object; where it is defined, ``<module>.<qualname>``.
    - ``default:<owner>.<name>``: the OWNER of the default, the function whose parameter
      ``name`` it is or the dataclass whose field ``name`` it is. For a decorated function the
      defaults read are the wrapped function's, whichever of the two is passed, unless the key
      is the wrapper's own (``<binding>.<wrapper>.<name>``). A parameter's scalar default is its
      repr, a ``StageParams`` default the digest of its form, a tuple, frozenset or regex its
      form; a dataclass field's default is the digest of its form.

    None where Pivot records no such text for ``obj``: a list as a constant, a dataclass field
    with no default, with a default factory (whose code is walked instead) or that a base class
    declares (its key is that base's), and a parameter default the source spells as a literal
    while its live value equals that literal with the same types at every level (the code hash
    covers it; one whose value differs is its text as above, or else the digest of its form); the
    walk records no ``default:`` key for any of them. Raises
    ``LookupError`` for a ``default:`` key whose function has no default of that name or whose
    dataclass has no field of that name, and ``ValueError`` for a key this function does not
    compute: ``self:``, ``wire:``, ``dist:``, ``module:``, ``byname:``, ``partial:``, ``owner:``,
    ``file:``, a loader's keys other than its methods' (its ``config`` among them), an output's
    ``tag``, and the ``default:`` keys of an lru_cache's ``cache_parameters``, a wrapper's
    ``__wrapped__`` and a pydantic model's ``model_config``.

    The ``const:`` and ``default:`` texts of tuples, frozensets and regexes may change when Pivot
    narrows module constants and defaults to scalars (a ``feat!`` to this module).
    """
    return fingerprint.manifest_value(key, obj)


def distribution_key_values(
    name: str, *, keyed_index_distributions: Collection[str] = ()
) -> list[str | None]:
    """For each install of the distribution ``name`` (normalised as PEP 503 names it, as a
    ``dist:<name>`` key does) that lies in a library location on ``sys.path``, in the order
    ``sys.path`` finds them: the value of ``dist:<name>`` when a stage reaches that install
    alone, or None when Pivot gives that install no key. It gives none to the install whose
    files are the running Pivot's own packages (``pivot``, and ``pivot_tui`` when found), an
    install from a package index unless ``keyed_index_distributions`` lists its name, an
    editable install, one from a remote archive, one whose ``direct_url.json`` it cannot
    classify, and one with no RECORD it can read. Empty when no such install is on the path.
    A stage that reaches two installs of one name records one value for both.

    No project or configuration is read. The optional names use the same PEP 508 validation
    and PEP 503 normalisation as ``core.keyed_index_distributions``. To match a project's
    configured stages, pass its resolved names explicitly."""
    names = config_models.validate_config_value(
        "core.keyed_index_distributions", keyed_index_distributions
    )
    return installed_distributions.install_key_values(
        name,
        sys.path,
        fingerprint._pivot_dir_names(),  # pyright: ignore[reportPrivateUsage] - the API is its public reader
        keyed_index_distributions=frozenset(cast("list[str]", names)),
    )


def handle_pipeline(handle: compose.ArtifactHandle) -> compose.Pipeline:
    """The pipeline that made ``handle`` (``pipeline.input(...)``, a stage's output, a mapped
    handle). A function, not an attribute: a handle's attributes name its stage's outputs."""
    return handle._pipeline  # pyright: ignore[reportPrivateUsage] - the API is the handle's public reader


def is_user_module(name: str) -> bool:
    """Whether Pivot takes the module ``name`` for user code, whose source it fingerprints,
    rather than library code it records by name; found without importing it or its packages."""
    return fingerprint._is_user_module_name(name)  # pyright: ignore[reportPrivateUsage] - the API is its public reader


def find_module_spec(name: str) -> importlib.machinery.ModuleSpec | None:
    """The spec Pivot finds for the module ``name`` when it judges it, found through the import
    finders without running a package's initializer; None when no finder locates it."""
    return fingerprint._module_spec_without_import(name)  # pyright: ignore[reportPrivateUsage] - the API is its public reader
